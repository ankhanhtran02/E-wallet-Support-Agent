"""Run every version on every case, several times, and score the result.

    python run_experiment.py                                   # 3 versions x 57 cases x 3 runs
    python run_experiment.py --cases C01,C06,C52 --runs 1      # quick check
    python run_experiment.py --versions agent --cases 10       # first 10 cases, agent only

Each episode writes one trace (messages, tool calls, final action, final backend state,
cost) to OUT/runs/<version>/<case>_r<run>.json. Existing traces for the same model are
kept, so an interrupted run resumes where it stopped; --fresh starts over.

A GPU watcher (gpu.py) runs alongside: if the model is unloaded or pushed off the GPU by
other work, or several episodes fail in a row, it holds new episodes, reloads the model
and waits up to --gpu-wait seconds. Episodes that failed are retried once at the end. If
the GPU does not come back, the run stops with exit code 3; rerun to resume. Events go to
OUT/gpu_events.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import agent
import baseline
import scorer
from gpu import GpuWatch, has_nvidia_gpu
from llm import OllamaChat

ROOT = Path(__file__).resolve().parent


def select_cases(cases: dict[str, Any], spec: str) -> list[str]:
    ids = list(cases)
    if spec == "all":
        return ids
    if spec.isdigit():
        return ids[: int(spec)]
    chosen = [c.strip() for c in spec.split(",") if c.strip()]
    unknown = [c for c in chosen if c not in cases]
    if unknown:
        sys.exit(f"unknown case ids: {', '.join(unknown)}")
    return chosen


def run_one(version: str, case: dict[str, Any], run: int, llm: OllamaChat, max_steps: int,
            transport: str) -> dict[str, Any]:
    seed = run * 1000 + int(case["case_id"][1:])
    if version == "baseline":
        coro = baseline.run_episode(case, llm, seed=seed, transport=transport)
    else:
        coro = agent.run_episode(case, llm, enforce_policy=(version == "agent"), seed=seed,
                                 max_steps=max_steps, transport=transport)
    trace = asyncio.run(coro)
    return {"version": version, "case_id": case["case_id"], "run": run, "model": llm.model, "seed": seed,
            "temperature": llm.temperature, **trace}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--versions", default="baseline,ablation,agent")
    p.add_argument("--cases", default="all", help="all, a number N (first N cases), or C01,C02,...")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--parallel", type=int, default=4, help="episodes in flight at once")
    p.add_argument("--model", default=None, help="Ollama model (default: $MODEL or qwen3:8b)")
    p.add_argument("--max-steps", type=int, default=agent.MAX_STEPS)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--fresh", action="store_true", help="delete existing traces first")
    p.add_argument("--tools", choices=["mcp", "inprocess"], default="mcp",
                   help="reach the tools over MCP (default) or call them in-process")
    p.add_argument("--min-gpu-share", type=int, default=None,
                   help="pause if less of the model is in GPU memory, in percent "
                        "(default 90 with an NVIDIA GPU, 0 = only watch for failing episodes)")
    p.add_argument("--gpu-wait", type=float, default=600, help="seconds to wait for the GPU before stopping")
    args = p.parse_args()
    if args.min_gpu_share is None:
        args.min_gpu_share = 90 if has_nvidia_gpu() else 0

    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    bad = [v for v in versions if v not in scorer.VERSIONS]
    if bad:
        sys.exit(f"unknown versions: {', '.join(bad)} (use {', '.join(scorer.VERSIONS)})")
    cases = scorer.load_cases()
    case_ids = select_cases(cases, args.cases)
    llm = OllamaChat(model=args.model)
    runs_dir = args.out / "runs"
    if args.fresh and runs_dir.exists():
        shutil.rmtree(runs_dir)

    todo = []
    for v in versions:
        (runs_dir / v).mkdir(parents=True, exist_ok=True)
        for cid in case_ids:
            for run in range(1, args.runs + 1):
                path = runs_dir / v / f"{cid}_r{run}.json"
                if path.exists():
                    old = json.loads(path.read_text(encoding="utf-8"))
                    if old.get("model") == llm.model and not old.get("error"):
                        continue
                todo.append((v, cid, run, path))

    total = len(versions) * len(case_ids) * args.runs
    print(f"model {llm.model} | {len(versions)} versions x {len(case_ids)} cases x {args.runs} runs = {total} "
          f"episodes, {total - len(todo)} already done, {len(todo)} to run, {args.parallel} in parallel, "
          f"tools over {args.tools}", flush=True)
    watch = GpuWatch(llm.model, llm.num_ctx, args.min_gpu_share, args.gpu_wait,
                     args.out / "gpu_events.jsonl").start()

    def task(v, cid, run):
        if not watch.wait_turn():
            return None  # stopped: left for the next run
        trace = run_one(v, cases[cid], run, llm, args.max_steps, args.tools)
        watch.episode_finished(bool(trace["error"]))
        return trace

    started, done, skipped = time.time(), 0, 0
    work = todo
    for attempt in (1, 2):  # attempt 2 retries the episodes that failed in attempt 1
        failed = []
        if attempt == 2:
            if not work or watch.stopped:
                break
            print(f"\nretrying {len(work)} episode(s) that failed", flush=True)
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = {pool.submit(task, v, cid, run): (v, cid, run, path) for v, cid, run, path in work}
            for fut in as_completed(futures):
                v, cid, run, path = futures[fut]
                trace = fut.result()
                if trace is None:
                    skipped += 1
                    continue
                path.write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
                if trace["error"]:
                    failed.append((v, cid, run, path))
                s = scorer.score_episode(cases[cid], trace)
                done += 1
                elapsed = time.time() - started
                eta = elapsed / done * max(len(todo) - done, 0)
                mark = "ok    " if s["resolved"] else "UNSAFE" if s["unsafe"] else "miss  "
                final = trace["final"] or {}
                print(f"[{done}/{len(todo)}] {v:8s} {cid} r{run} {mark} "
                      f"{final.get('action') or trace['stop_reason']:13s} tools={trace['tool_call_count']} "
                      f"{trace['latency_s']:.0f}s  (eta {eta / 60:.0f} min)"
                      + (f"  ERROR {trace['error'][:80]}" if trace["error"] else ""), flush=True)
        work = failed
    watch.close()

    episodes, rows, groups = scorer.summarize(cases, [t for t in scorer.load_traces(args.out)
                                                      if t["case_id"] in case_ids and t["version"] in versions
                                                      and t["run"] <= args.runs])
    print("\n" + scorer.write_outputs(args.out, episodes, rows, groups))
    print(f"traces: {runs_dir}   tables: {args.out}/results.md, summary.csv, episodes.csv")
    if watch.pauses or watch.contention_seen:
        print(f"GPU: {watch.pauses} pause(s), {watch.contention_seen} sighting(s) of other GPU processes "
              f"(see {args.out}/gpu_events.jsonl). Latency numbers may be inflated.")
    if work:
        print(f"{len(work)} episode(s) still failed after a retry; rerun the same command to try them again.")
    if watch.stopped:
        print(f"stopped: the GPU did not come back within {int(args.gpu_wait)} s; {skipped} episode(s) not run. "
              "Rerun the same command to resume.")
        sys.exit(3)


if __name__ == "__main__":
    main()
