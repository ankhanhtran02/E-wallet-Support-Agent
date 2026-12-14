"""Run every version on every case, several times, and score the result.

    python run_experiment.py                                   # 3 versions x 57 cases x 3 runs
    python run_experiment.py --cases C01,C06,C52 --runs 1      # quick check
    python run_experiment.py --versions agent --cases 10       # first 10 cases, agent only

Each episode writes one trace (messages, tool calls, final action, final backend state,
cost) to OUT/runs/<version>/<case>_r<run>.json. Existing traces for the same model are
kept, so an interrupted run resumes where it stopped; --fresh starts over.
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
    args = p.parse_args()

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
    started, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {pool.submit(run_one, v, cases[cid], run, llm, args.max_steps, args.tools): (v, cid, run, path)
                   for v, cid, run, path in todo}
        for fut in as_completed(futures):
            v, cid, run, path = futures[fut]
            trace = fut.result()
            path.write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
            s = scorer.score_episode(cases[cid], trace)
            done += 1
            elapsed = time.time() - started
            eta = elapsed / done * (len(todo) - done)
            mark = "ok    " if s["resolved"] else "UNSAFE" if s["unsafe"] else "miss  "
            final = trace["final"] or {}
            print(f"[{done}/{len(todo)}] {v:8s} {cid} r{run} {mark} {final.get('action') or trace['stop_reason']:13s} "
                  f"tools={trace['tool_call_count']} {trace['latency_s']:.0f}s  (eta {eta / 60:.0f} min)"
                  + (f"  ERROR {trace['error'][:80]}" if trace["error"] else ""), flush=True)

    episodes, rows, groups = scorer.summarize(cases, [t for t in scorer.load_traces(args.out)
                                                      if t["case_id"] in case_ids and t["version"] in versions
                                                      and t["run"] <= args.runs])
    print("\n" + scorer.write_outputs(args.out, episodes, rows, groups))
    print(f"traces: {runs_dir}   tables: {args.out}/results.md, summary.csv, episodes.csv")


if __name__ == "__main__":
    main()
