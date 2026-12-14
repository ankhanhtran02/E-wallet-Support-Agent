#!/usr/bin/env bash
# One command for everything: Python env, Ollama, model, case check, tests, experiment, results.
#
#   ./run.sh                     full experiment: 3 versions x 57 cases x 3 runs with qwen3:8b
#   ./run.sh --smoke             3 cases x 1 run, to check the setup (a few minutes on a GPU)
#   ./run.sh --setup-only        install and test, run nothing
#   ./run.sh --help              all options
#
# Needs Linux (x86_64 or arm64, e.g. NVIDIA GB10 / DGX Spark), Python 3.10+, curl and
# internet access for the first run. No sudo: Ollama is downloaded into .tools/ unless one
# is already installed or running. Everything is resumable; rerun the same command after
# an interruption and finished episodes are kept.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)

MODEL=${MODEL:-qwen3:8b}
RUNS=${RUNS:-3}
CASES=${CASES:-all}
PARALLEL=${PARALLEL:-8}
VERSIONS=${VERSIONS:-baseline,ablation,agent}
OUT=${OUT:-results}
OLLAMA_VERSION=${OLLAMA_VERSION:-latest}
OLLAMA_HOST=${OLLAMA_HOST:-127.0.0.1:11434}
SETUP_ONLY=0
FRESH=""

usage() {
  cat <<EOF
Usage: ./run.sh [options]   (options can also be set as environment variables)

  --smoke             quick check: cases C01,C06,C52, 1 run, output in results/smoke
  --model NAME        Ollama model                      (MODEL, default qwen3:8b)
  --runs N            runs per case and version         (RUNS, default 3)
  --cases SPEC        all | N (first N) | C01,C02,...   (CASES, default all)
  --versions LIST     baseline,ablation,agent           (VERSIONS)
  --parallel N        episodes in flight at once        (PARALLEL, default 8)
  --out DIR           where traces and tables go        (OUT, default results)
  --fresh             delete earlier traces in OUT first
  --setup-only        install, check and test; run no episodes
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) CASES=C01,C06,C52; RUNS=1; OUT=results/smoke; shift ;;
    --model) MODEL=$2; shift 2 ;;
    --runs) RUNS=$2; shift 2 ;;
    --cases) CASES=$2; shift 2 ;;
    --versions) VERSIONS=$2; shift 2 ;;
    --parallel) PARALLEL=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --fresh) FRESH=--fresh; shift ;;
    --setup-only) SETUP_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1"; usage; exit 1 ;;
  esac
done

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
stop_ollama() { [[ -n "$STARTED_OLLAMA" ]] && kill "$STARTED_OLLAMA" 2>/dev/null && echo "stopped the Ollama server this script started"; true; }
trap stop_ollama EXIT

if curl -sf "$OLLAMA_URL/api/version" >/dev/null; then
  echo "using the Ollama server already running at $OLLAMA_URL"
  echo "(its own OLLAMA_NUM_PARALLEL setting limits how many of the $PARALLEL episodes run at once)"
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
  echo "starting $OLLAMA_BIN serve (log: .tools/ollama.log)"
  OLLAMA_NUM_PARALLEL=$PARALLEL OLLAMA_KEEP_ALIVE=2h OLLAMA_FLASH_ATTENTION=1 \
    nohup "$OLLAMA_BIN" serve > .tools/ollama.log 2>&1 &
  STARTED_OLLAMA=$!
  for _ in $(seq 60); do curl -sf "$OLLAMA_URL/api/version" >/dev/null && break; sleep 1; done
  curl -sf "$OLLAMA_URL/api/version" >/dev/null || die "Ollama did not start; see .tools/ollama.log"
fi
echo "Ollama $(curl -s "$OLLAMA_URL/api/version" | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["version"])')"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sed 's/^/GPU: /' || echo "no NVIDIA GPU found: the model will run on the CPU, slowly"

# ---------------------------------------------------------------- 3. Model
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
curl -sf "$OLLAMA_URL/api/generate" -d "{\"model\": \"$MODEL\", \"prompt\": \"hi\", \"stream\": false, \"think\": false, \"options\": {\"num_predict\": 1}}" >/dev/null \
  || die "$MODEL does not answer; see .tools/ollama.log"
curl -s "$OLLAMA_URL/api/ps" | .venv/bin/python -c '
import json, sys
for m in json.load(sys.stdin).get("models", []):
    share = m.get("size_vram", 0) / max(m.get("size", 1), 1)
    note = "" if share > 0.9 else "  <- mostly on CPU: expect slow runs"
    print(m["name"], "loaded,", format(share, ".0%"), "in GPU memory" + note)'

# ---------------------------------------------------------------- 4. Cases and tests
step "Cases: regenerate and compare with cases.jsonl"
.venv/bin/python generate_cases.py --out .tools/cases_check.jsonl | tail -1
cmp -s .tools/cases_check.jsonl cases.jsonl && echo "cases.jsonl is identical to a fresh generation" \
  || die "cases.jsonl differs from generate_cases.py output; run: .venv/bin/python generate_cases.py"

step "Unit tests"
.venv/bin/python -m pytest -q

if [[ "$SETUP_ONLY" == 1 ]]; then
  step "Setup done (--setup-only); run ./run.sh or ./run.sh --smoke next"
  exit 0
fi

# ---------------------------------------------------------------- 5. Experiment
step "Experiment: model $MODEL, versions $VERSIONS, cases $CASES, $RUNS run(s), $PARALLEL in parallel"
MODEL=$MODEL .venv/bin/python run_experiment.py --model "$MODEL" --versions "$VERSIONS" --cases "$CASES" \
  --runs "$RUNS" --parallel "$PARALLEL" --out "$OUT" $FRESH

step "Done. Results table: $OUT/results.md   per-episode scores: $OUT/episodes.csv   traces: $OUT/runs/"
