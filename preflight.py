"""Check a short live run before the full experiment starts (called by run.sh).

    python preflight.py results/preflight --cases all --runs 3 --parallel 8

Reads the preflight traces and exits non-zero, with the reason, if:
  * any episode hit an error (Ollama or the MCP tool server failed);
  * the agent made no tool call at all (the model is not calling tools);
  * no episode produced a final answer (the model ignores the output format).
Otherwise it prints how long each version took per episode and estimates the full run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import mean

import scorer
from run_experiment import select_cases


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--cases", default="all")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--versions", default="baseline,ablation,agent")
    args = p.parse_args()

    traces = scorer.load_traces(args.out)
    if not traces:
        print("preflight: no traces were written")
        return 1
    problems = [f"{t['version']} {t['case_id']}: {t['error']}" for t in traces if t.get("error")]
    agent_traces = [t for t in traces if t["version"] != "baseline"]
    if agent_traces and not any(t["tool_call_count"] for t in agent_traces):
        problems.append("the agent made no tool calls: the model does not use tools")
    if not any(t.get("final") for t in traces):
        problems.append("no episode produced a final answer")

    print(f"preflight: {len(traces)} episodes, transport {traces[0].get('tool_transport', '?')}")
    seconds = {}
    for v in scorer.VERSIONS:
        lat = [t["latency_s"] for t in traces if t["version"] == v]
        if lat:
            seconds[v] = mean(lat)
            print(f"  {scorer.VERSIONS[v]:28s} {mean(lat):6.1f} s per episode")
    if problems:
        print("preflight FAILED:")
        for line in problems:
            print("  - " + line[:300])
        return 1

    n_cases = len(select_cases(scorer.load_cases(), args.cases))
    versions = [v for v in args.versions.split(",") if v in seconds]
    total = sum(seconds[v] for v in versions) * n_cases * args.runs / max(args.parallel, 1)
    print(f"preflight passed. Estimated full run: {len(versions)} versions x {n_cases} cases x {args.runs} runs, "
          f"about {total / 60:.0f} min with {args.parallel} in parallel (rough: assumes the server runs "
          f"{args.parallel} requests at once)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
