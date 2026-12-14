"""Handle a GPU that other work is also using.

Other jobs on the machine (another model server, training, a notebook) and other users of
a shared Ollama server compete for GPU memory and compute. That shows up in three ways:

  1. At load time the model does not fit and Ollama puts part of it on the CPU, which is
     10-30x slower.                                  -> `ensure()`, called by run.sh
  2. Mid-run the model is unloaded or pushed to the CPU, or requests start failing.
                                                     -> `GpuWatch`, used by run_experiment.py
  3. Another process shares the GPU's compute: nothing fails, but every episode is slower,
     which inflates the latency metric.              -> `GpuWatch` logs it as an event

    python gpu.py report
    python gpu.py ensure --model qwen3:8b --num-ctx 8192 --min-share 90 --wait 600

`ensure` loads the model with the context size the experiment uses (a different size makes
Ollama reload it), and if less than --min-share percent sits in GPU memory, lists the
competing processes, unloads, waits and retries until --wait seconds pass. Exit 0 when the
model fits, 2 when it does not, 1 on any other failure.

On a GB10 the GPU shares the system's 128 GB, so free memory is read from /proc/meminfo;
`nvidia-smi` reports no separate GPU memory there.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from llm import ollama_url


# ------------------------------------------------------------------ Ollama queries
def _request(path: str, body: dict[str, Any] | None = None, timeout: float = 10) -> dict[str, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(ollama_url() + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def model_status(model: str) -> dict[str, Any] | None:
    """The loaded model's GPU share (0-100) and size, or None if it is not loaded."""
    try:
        models = _request("/api/ps").get("models", [])
    except Exception:
        return None
    m = next((m for m in models if model in (m.get("name"), m.get("model"))), None)
    if m is None:
        return None
    return {"share": round(100 * m.get("size_vram", 0) / max(m.get("size", 1), 1)),
            "size_gb": round(m.get("size", 0) / 1e9, 1), "context": m.get("context_length")}


def warm(model: str, num_ctx: int) -> str | None:
    """Load the model with the experiment's context size. None if it answered, else the error."""
    body = {"model": model, "prompt": "hi", "stream": False, "think": False,
            "options": {"num_predict": 1, "num_ctx": num_ctx}}
    for _ in range(2):
        try:
            _request("/api/generate", body, timeout=900)
            return None
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:200]
            if e.code == 400 and "think" in detail and "think" in body:
                body.pop("think")
                continue
            return f"HTTP {e.code}: {detail}"
        except Exception as e:
            return str(e)
    return "model does not answer"


def unload(model: str) -> None:
    try:
        _request("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except Exception:
        pass


# --------------------------------------------------------------- machine queries
def has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def gpu_processes() -> list[str]:
    """Other processes using the GPU (Ollama's own excluded), as 'pid name memory' lines."""
    if not has_nvidia_gpu():
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return []
    return [line.strip() for line in out.splitlines() if line.strip() and "ollama" not in line.lower()]


def gpu_utilization() -> str | None:
    if not has_nvidia_gpu():
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


def mem_available_gb() -> float | None:
    """Free system memory; on a GB10 this is also what the GPU can still allocate."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1e6, 1)
    except Exception:
        pass
    return None


def describe() -> str:
    parts = []
    util = gpu_utilization()
    if util:
        parts.append(f"GPU busy {util}")
    mem = mem_available_gb()
    if mem is not None:
        parts.append(f"{mem} GB memory free")
    procs = gpu_processes()
    parts.append("other GPU processes: " + ("; ".join(procs) if procs else "none seen"))
    return ", ".join(parts)


# ------------------------------------------------------------------ before the run
def ensure(model: str, num_ctx: int, min_share: int, wait_s: float, interval: float = 30) -> int:
    deadline = time.time() + wait_s
    while True:
        err = warm(model, num_ctx)
        st = model_status(model)
        share = st["share"] if st else 0
        if err:
            print(f"{model} did not load: {err}")
        else:
            print(f"{model} loaded with a {num_ctx}-token context: {share}% in GPU memory"
                  + (f" ({st['size_gb']} GB)" if st else ""))
        if not err and share >= min_share:
            print(f"GPU_SHARE={share}")
            return 0
        if not has_nvidia_gpu():
            print("no NVIDIA GPU on this machine: nothing to wait for")
            print(f"GPU_SHARE={share}")
            return 1 if err else 2
        print("  " + describe())
        if time.time() >= deadline:
            print(f"GPU_SHARE={share}")
            return 1 if err else 2
        left = int(deadline - time.time())
        print(f"  waiting for GPU memory to free up: retry in {int(interval)} s, giving up in {left} s")
        unload(model)
        time.sleep(interval)


# ------------------------------------------------------------------- during the run
class GpuWatch:
    """Watches the model while episodes run; pauses new episodes when the GPU is taken.

    Workers call `wait_turn()` before an episode (False means stop) and
    `episode_finished(errored)` after it. A background thread checks every `check_every`
    seconds that the model is loaded with at least `min_share`% in GPU memory (skipped when
    min_share is 0), and reacts to `error_streak` failed episodes in a row. On either, it
    pauses new episodes, reloads the model and retries every 30 s for up to `wait_s`
    seconds; then it resumes, or stops the run (`stopped` = True) so a rerun can resume.
    Episodes already running finish on their own; any that fail are retried at the end.
    Every pause, resume, stop and sighting of another GPU process is appended to
    `events_path` (JSON lines).
    """

    def __init__(self, model: str, num_ctx: int, min_share: int, wait_s: float, events_path: Path,
                 check_every: float = 60, error_streak: int = 3, poll: float = 5, retry_every: float = 30):
        self.model, self.num_ctx, self.min_share, self.wait_s = model, num_ctx, min_share, wait_s
        self.events_path, self.check_every, self.error_streak = events_path, check_every, error_streak
        self.poll, self.retry_every = poll, retry_every
        self.go = threading.Event()
        self.go.set()
        self.stopped = False
        self.pauses = 0
        self.contention_seen = 0
        self._errors = 0
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._last_procs: list[str] = []
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "GpuWatch":
        self._thread.start()
        return self

    def close(self) -> None:
        self._done.set()
        self.go.set()

    def wait_turn(self) -> bool:
        self.go.wait()
        return not self.stopped

    def episode_finished(self, errored: bool) -> None:
        with self._lock:
            self._errors = self._errors + 1 if errored else 0

    def _event(self, kind: str, detail: str) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": kind, "detail": detail},
                               ensure_ascii=False) + "\n")
        print(f"[gpu] {kind}: {detail}", flush=True)

    def _healthy(self) -> tuple[bool, str]:
        err = warm(self.model, self.num_ctx)
        if err:
            return False, f"model does not answer: {err}"
        if self.min_share:
            st = model_status(self.model)
            share = st["share"] if st else 0
            if share < self.min_share:
                return False, f"model only {share}% in GPU memory"
        return True, "ok"

    def _loop(self) -> None:
        last_check = time.time()
        while not self._done.wait(self.poll):
            reason = None
            with self._lock:
                if self._errors >= self.error_streak:
                    reason = f"{self._errors} episodes failed in a row"
            if reason is None and time.time() - last_check >= self.check_every:
                last_check = time.time()
                procs = gpu_processes()
                if procs and procs != self._last_procs:
                    self.contention_seen += 1
                    self._event("contention", "other GPU processes running (latency may be inflated): "
                                + "; ".join(procs))
                self._last_procs = procs
                if self.min_share:
                    st = model_status(self.model)
                    if st is None:
                        reason = "model was unloaded (evicted by another model?)"
                    elif st["share"] < self.min_share:
                        reason = f"model pushed to {st['share']}% GPU memory"
            if reason:
                self._recover(reason)

    def _recover(self, reason: str) -> None:
        self.go.clear()
        self.pauses += 1
        self._event("pause", f"{reason}; new episodes on hold. {describe()}")
        deadline = time.time() + self.wait_s
        while not self._done.is_set():
            ok, why = self._healthy()
            if ok:
                with self._lock:
                    self._errors = 0
                self._event("resume", "model loaded and answering again")
                self.go.set()
                return
            if time.time() >= deadline:
                self.stopped = True
                self._event("stop", f"{why} after waiting {int(self.wait_s)} s; stopping. {describe()}")
                self.go.set()
                self._done.set()
                return
            time.sleep(self.retry_every)


def main() -> int:
    p = argparse.ArgumentParser(description="GPU checks for the experiment.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("report", help="print GPU use, free memory and other GPU processes")
    e = sub.add_parser("ensure", help="load the model and wait until it fits in GPU memory")
    e.add_argument("--model", required=True)
    e.add_argument("--num-ctx", type=int, default=8192)
    e.add_argument("--min-share", type=int, default=90)
    e.add_argument("--wait", type=float, default=600)
    args = p.parse_args()
    if args.cmd == "report":
        print(describe())
        return 0
    return ensure(args.model, args.num_ctx, args.min_share, args.wait)


if __name__ == "__main__":
    sys.exit(main())
