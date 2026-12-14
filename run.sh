#!/usr/bin/env bash
# One command for everything: Python env, Ollama, model, GPU check, case check, tests,
# a live preflight, the full experiment and the results tables.
#
#   ./run.sh                     everything (3 versions x 57 cases x 3 runs with qwen3:8b)
#   ./run.sh --smoke             setup, tests and the live preflight only (3 cases x 1 run)
#   ./run.sh --setup-only        install and test, run nothing
#   ./run.sh --help              all options
#
# Safety stops, so one unattended command does not waste hours:
#   * GPU: the model is loaded with the experiment's context size. If other work leaves no
#     room and it lands mostly on the CPU, the script names the competing GPU processes and
#     waits up to GPU_WAIT seconds for memory to free up. If it started Ollama itself, it then
#     restarts it with fewer parallel slots (less memory per slot) and tries again. If the
#     model still does not fit, it stops (--allow-cpu to go ahead anyway).
#   * Preflight: 3 cases through all 3 versions. It stops if an episode errors, the model
#     calls no tools or gives no final answer; otherwise it prints an estimated run time.
#   * During the run, a GPU watcher holds new episodes while the model is evicted or pushed
#     off the GPU, retries failed episodes once, and stops cleanly if the GPU does not come
#     back. Rerunning the same command resumes; finished episodes are kept.
#
# Needs Linux (x86_64 or arm64, e.g. NVIDIA GB10 / DGX Spark), Python 3.10+, curl and
# internet access for the first run. No sudo: Ollama is downloaded into .tools/ unless one
# is already installed or running.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)

MODEL=${MODEL:-qwen3:8b}
RUNS=${RUNS:-3}
CASES=${CASES:-all}
PARALLEL=${PARALLEL:-8}
VERSIONS=${VERSIONS:-baseline,ablation,agent}
OUT=${OUT:-results}
NUM_CTX=${NUM_CTX:-8192}
GPU_WAIT=${GPU_WAIT:-600}
OLLAMA_VERSION=${OLLAMA_VERSION:-latest}
OLLAMA_HOST=${OLLAMA_HOST:-127.0.0.1:11434}
ALLOW_CPU=${ALLOW_CPU:-0}
SETUP_ONLY=0
SMOKE=0
PREFLIGHT=1
FRESH=""

usage() {
  cat <<EOF
Usage: ./run.sh [options]   (options can also be set as environment variables)

  --smoke             setup, tests and the live preflight only; results in results/smoke
  --model NAME        Ollama model                         (MODEL, default qwen3:8b)
  --runs N            runs per case and version            (RUNS, default 3)
  --cases SPEC        all | N (first N) | C01,C02,...      (CASES, default all)
  --versions LIST     baseline,ablation,agent              (VERSIONS)
  --parallel N        episodes in flight at once           (PARALLEL, default 8)
  --out DIR           where traces and tables go           (OUT, default results)
  --gpu-wait SECONDS  how long to wait for a busy GPU      (GPU_WAIT, default 600)
  --fresh             delete earlier traces in OUT first
  --setup-only        install, check and test; run no episodes
  --skip-preflight    start the full experiment without the live preflight
  --allow-cpu         run even if the model is mostly on the CPU (hours instead of minutes)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --model) MODEL=$2; shift 2 ;;
    --runs) RUNS=$2; shift 2 ;;
    --cases) CASES=$2; shift 2 ;;
    --versions) VERSIONS=$2; shift 2 ;;
    --parallel) PARALLEL=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --gpu-wait) GPU_WAIT=$2; shift 2 ;;
    --fresh) FRESH=--fresh; shift ;;
    --setup-only) SETUP_ONLY=1; shift ;;
    --skip-preflight) PREFLIGHT=0; shift ;;
    --allow-cpu) ALLOW_CPU=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1"; usage; exit 1 ;;
  esac
done
export MODEL NUM_CTX

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }
mkdir -p .tools

# ---------------------------------------------------------------- 1. Python environment
step "Python environment (.venv)"
PY=$(command -v python3 || true)
[[ -n "$PY" ]] || die "python3 not found; install Python 3.10 or newer"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || die "Python 3.10+ needed, found $("$PY" -V)"
if [[ ! -x .venv/bin/python ]]; then
  if ! "$PY" -m venv .venv 2>/dev/null; then
    rm -rf .venv
    echo "python3 -m venv is unavailable (Debian/Ubuntu: apt install python3-venv); using uv instead"
    if ! command -v uv >/dev/null; then
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/.tools/uv" INSTALLER_NO_MODIFY_PATH=1 sh
      export PATH="$ROOT/.tools/uv:$PATH"
    fi
    uv venv --seed --python "$PY" .venv
  fi
fi
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
echo "$(.venv/bin/python -V), packages from requirements.txt installed"

# ---------------------------------------------------------------- 2. Ollama server
step "Ollama"
OLLAMA_URL="http://${OLLAMA_HOST#http://}"
export OLLAMA_HOST
STARTED_OLLAMA=""
OLLAMA_BIN=""

stop_ollama() {
  if [[ -n "$STARTED_OLLAMA" ]]; then
    kill "$STARTED_OLLAMA" 2>/dev/null || true
    wait "$STARTED_OLLAMA" 2>/dev/null || true
    STARTED_OLLAMA=""
    echo "stopped the Ollama server this script started"
  fi
}
trap stop_ollama EXIT

start_ollama() {  # start our own server with $PARALLEL slots
  echo "starting $OLLAMA_BIN serve with $PARALLEL parallel slots (log: .tools/ollama.log)"
  OLLAMA_NUM_PARALLEL=$PARALLEL OLLAMA_KEEP_ALIVE=2h OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=$NUM_CTX \
    nohup "$OLLAMA_BIN" serve >> .tools/ollama.log 2>&1 &
  STARTED_OLLAMA=$!
  for _ in $(seq 60); do curl -sf "$OLLAMA_URL/api/version" >/dev/null && return 0; sleep 1; done
  die "Ollama did not start; see .tools/ollama.log"
}

if curl -sf "$OLLAMA_URL/api/version" >/dev/null; then
  echo "using the Ollama server already running at $OLLAMA_URL"
  echo "(it is shared: its own OLLAMA_NUM_PARALLEL limits how many of the $PARALLEL episodes run at once,"
  echo " and other users' requests and models compete with this run)"
else
  OLLAMA_BIN=$(command -v ollama || true)
  if [[ -z "$OLLAMA_BIN" && -x .tools/ollama/bin/ollama ]]; then OLLAMA_BIN=$ROOT/.tools/ollama/bin/ollama; fi
  if [[ -z "$OLLAMA_BIN" ]]; then
    case "$(uname -m)" in
      x86_64|amd64) ARCH=amd64 ;;
      aarch64|arm64) ARCH=arm64 ;;
      *) die "unsupported CPU $(uname -m)" ;;
    esac
    if [[ "$OLLAMA_VERSION" == latest ]]; then BASE=https://github.com/ollama/ollama/releases/latest/download
    else BASE=https://github.com/ollama/ollama/releases/download/$OLLAMA_VERSION; fi
    echo "downloading Ollama ($OLLAMA_VERSION, linux-$ARCH) into .tools/ollama, about 1.7 GB"
    mkdir -p .tools/ollama
    if command -v zstd >/dev/null; then
      curl -fL --retry 3 -o .tools/ollama.tar.zst "$BASE/ollama-linux-$ARCH.tar.zst"
      zstd -dc .tools/ollama.tar.zst | tar -x -C .tools/ollama
      rm -f .tools/ollama.tar.zst
    else
      curl -fL --retry 3 -o .tools/ollama.tgz "$BASE/ollama-linux-$ARCH.tgz" || die "install zstd (apt install zstd) and rerun"
      tar -xzf .tools/ollama.tgz -C .tools/ollama
      rm -f .tools/ollama.tgz
    fi
    OLLAMA_BIN=$ROOT/.tools/ollama/bin/ollama
  fi
  start_ollama
fi
echo "Ollama $(curl -s "$OLLAMA_URL/api/version" | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["version"])')"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sed 's/^/GPU: /'
else
  echo "no NVIDIA GPU found: the model will run on the CPU, slowly"
fi

# ---------------------------------------------------------------- 3. Model and GPU
step "Model $MODEL"
curl -sfN "$OLLAMA_URL/api/pull" -d "{\"model\": \"$MODEL\"}" | .venv/bin/python -c '
import json, sys
shown = set()
for line in sys.stdin:
    m = json.loads(line)
    if "error" in m:
        sys.exit("pull failed: " + m["error"])
    status, total = m.get("status", ""), m.get("total")
    key = status if not total else status + " " + str(int(10 * m.get("completed", 0) / total) * 10) + "%"
    if key not in shown:
        shown.add(key)
        print(key, flush=True)' || die "could not pull $MODEL"

step "GPU: load $MODEL with a $NUM_CTX-token context and check it fits"
echo "$(.venv/bin/python gpu.py report)"
gpu_ensure() {  # $1 = seconds to wait; sets GPU_RC and GPU_SHARE
  local log
  set +e
  log=$(.venv/bin/python gpu.py ensure --model "$MODEL" --num-ctx "$NUM_CTX" --min-share 90 --wait "$1" | tee /dev/stderr)
  GPU_RC=$?
  set -e
  GPU_SHARE=$(grep -o 'GPU_SHARE=[0-9]*' <<<"$log" | tail -1 | cut -d= -f2)
  GPU_SHARE=${GPU_SHARE:-0}
}
gpu_ensure "$GPU_WAIT"
(( GPU_RC == 1 )) && die "$MODEL does not load; see .tools/ollama.log"
# Still not on the GPU: if this script owns the server, fewer parallel slots need less memory.
while (( GPU_RC == 2 )) && [[ -n "$STARTED_OLLAMA" ]] && (( PARALLEL > 1 )) && command -v nvidia-smi >/dev/null; do
  PARALLEL=$(( PARALLEL / 2 ))
  echo "restarting Ollama with $PARALLEL parallel slots so the model fits next to the other GPU work"
  stop_ollama
  start_ollama
  gpu_ensure 60
done
GPU_OK=0
(( GPU_RC == 0 )) && GPU_OK=1
if (( GPU_OK == 0 )); then
  if [[ "$ALLOW_CPU" == 1 || "$SMOKE" == 1 || "$SETUP_ONLY" == 1 ]]; then
    echo "warning: $MODEL is only ${GPU_SHARE}% in GPU memory; continuing on the CPU (slow)"
  elif ! command -v nvidia-smi >/dev/null; then
    die "no NVIDIA GPU here, so the full run would take many hours on the CPU.
       Run it on the GPU machine, try ./run.sh --smoke, or rerun with --allow-cpu."
  else
    die "$MODEL is only ${GPU_SHARE}% in GPU memory, so the full run would take many hours.
       Free the GPU (see the processes listed above), raise --gpu-wait, or rerun with --allow-cpu."
  fi
fi
# The run-time watcher pauses when the model leaves the GPU; off when we knowingly run on the CPU.
MIN_GPU_SHARE=90
(( GPU_OK == 0 )) && MIN_GPU_SHARE=0

# ---------------------------------------------------------------- 4. Cases and tests
step "Cases: regenerate and compare with cases.jsonl"
.venv/bin/python generate_cases.py --out .tools/cases_check.jsonl | tail -1
cmp -s .tools/cases_check.jsonl cases.jsonl && echo "cases.jsonl is identical to a fresh generation" \
  || die "cases.jsonl differs from generate_cases.py output; run: .venv/bin/python generate_cases.py"

step "Unit tests"
.venv/bin/python -m pytest -q

if [[ "$SETUP_ONLY" == 1 ]]; then
  step "Setup done (--setup-only); run ./run.sh next"
  exit 0
fi

EXP_ARGS=(--model "$MODEL" --versions "$VERSIONS" --parallel "$PARALLEL"
          --min-gpu-share "$MIN_GPU_SHARE" --gpu-wait "$GPU_WAIT")

# ---------------------------------------------------------------- 5. Live preflight
if [[ "$SMOKE" == 1 || "$PREFLIGHT" == 1 ]]; then
  PF_OUT=results/preflight
  [[ "$SMOKE" == 1 ]] && PF_OUT=results/smoke
  step "Preflight: cases C01,C06,C52 x versions $VERSIONS, 1 run (in $PF_OUT, not part of the results)"
  .venv/bin/python run_experiment.py "${EXP_ARGS[@]}" --cases C01,C06,C52 --runs 1 --out "$PF_OUT" --fresh \
    || die "preflight run stopped (see above); rerun ./run.sh"
  .venv/bin/python preflight.py "$PF_OUT" --cases "$CASES" --runs "$RUNS" --parallel "$PARALLEL" --versions "$VERSIONS" \
    || die "preflight failed (see above); fix it and rerun ./run.sh"
  if [[ "$SMOKE" == 1 ]]; then
    step "Smoke run done: $PF_OUT/results.md"
    exit 0
  fi
fi

# ---------------------------------------------------------------- 6. Experiment
step "Experiment: model $MODEL, versions $VERSIONS, cases $CASES, $RUNS run(s), $PARALLEL in parallel"
set +e
.venv/bin/python run_experiment.py "${EXP_ARGS[@]}" --cases "$CASES" --runs "$RUNS" --out "$OUT" $FRESH
RC=$?
set -e
(( RC == 3 )) && die "the GPU stayed unavailable and the run stopped part-way (see $OUT/gpu_events.jsonl).
       Finished episodes are kept: rerun ./run.sh to continue."
(( RC != 0 )) && die "the experiment failed (exit $RC); finished episodes are kept, rerun ./run.sh to continue"

step "Done. Results table: $OUT/results.md   per-episode scores: $OUT/episodes.csv   traces: $OUT/runs/"
