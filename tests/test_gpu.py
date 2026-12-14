"""The GPU watcher pauses, resumes and stops as other work takes and frees the GPU (Ollama faked)."""
import json
import time

import gpu


def fake_gpu(monkeypatch, states):
    """states: list of (answers, share or None if unloaded), consumed one per health probe."""
    current = {"i": 0}

    def status(model):
        _, share = states[min(current["i"], len(states) - 1)]
        return None if share is None else {"share": share, "size_gb": 5.0, "context": 8192}

    def warm(model, num_ctx):
        answers, _ = states[min(current["i"], len(states) - 1)]
        current["i"] += 1
        return None if answers else "connection refused"

    monkeypatch.setattr(gpu, "model_status", status)
    monkeypatch.setattr(gpu, "warm", warm)
    monkeypatch.setattr(gpu, "gpu_processes", lambda: ["4242, python, 30000 MiB"])
    monkeypatch.setattr(gpu, "describe", lambda: "test machine")


def watch(tmp_path, **kw):
    args = dict(min_share=90, wait_s=1.0, check_every=0.02, poll=0.01, retry_every=0.02)
    args.update(kw)
    return gpu.GpuWatch("m", 8192, events_path=tmp_path / "ev.jsonl", **args)


def events(tmp_path):
    return [json.loads(l)["event"] for l in (tmp_path / "ev.jsonl").read_text().splitlines()]


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end and not cond():
        time.sleep(0.01)
    return cond()


def test_pause_when_pushed_off_gpu_then_resume(monkeypatch, tmp_path):
    # first check sees 40% on GPU; the next probe finds it back at 100%
    fake_gpu(monkeypatch, [(True, 40), (True, 100)])
    w = watch(tmp_path).start()
    assert wait_for(lambda: "resume" in events(tmp_path) if (tmp_path / "ev.jsonl").exists() else False)
    w.close()
    ev = events(tmp_path)
    assert ev.index("pause") < ev.index("resume") and "contention" in ev
    assert not w.stopped and w.wait_turn()


def test_stop_when_gpu_never_comes_back(monkeypatch, tmp_path):
    fake_gpu(monkeypatch, [(True, None)])  # model stays unloaded
    w = watch(tmp_path, wait_s=0.1).start()
    assert wait_for(lambda: w.stopped)
    assert not w.wait_turn()
    assert events(tmp_path)[-1] == "stop"


def test_error_streak_triggers_recovery_without_gpu_check(monkeypatch, tmp_path):
    fake_gpu(monkeypatch, [(True, 0)])  # CPU-only machine: share check off (min_share 0)
    w = watch(tmp_path, min_share=0).start()
    for _ in range(3):
        w.episode_finished(errored=True)
    assert wait_for(lambda: (tmp_path / "ev.jsonl").exists() and "resume" in events(tmp_path))
    w.close()
    assert "failed in a row" in (tmp_path / "ev.jsonl").read_text()
