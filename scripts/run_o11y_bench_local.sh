#!/usr/bin/env bash
set -euo pipefail

# Local deterministic observability benchmark runner.
# Runs the zero-API-key offline 24-task suite against any OpenAI-compatible
# endpoint (Neutrino-2 raw, Neutrino-2 + RAG gateway, or MLX Qwen3.5),
# and documents how to run optional live Docker grafana/o11y-bench runs.
#
# Usage:
#   ./scripts/run_o11y_bench_local.sh [options]
#
# Options:
#   --base-url URL        OpenAI-compatible base URL (default: http://127.0.0.1:8080/v1)
#   --model ID            Model identifier (default: neutrino-2)
#   --api-key KEY         API key (default: local)
#   --label NAME          Label for report (default: same as model)
#   --output PATH         JSON report path (default: reports/<label>.json)
#   --k N                 Attempts per task for Pass^k (default: 1)
#   --tasks SELECTOR      all or comma-separated IDs/categories (default: all)
#   --max-steps N         Max tool turns per task (default: 8)
#   --save-traj PATH      Optional JSONL trajectory export path
#   --docker-o11y-bench   Run optional live Docker grafana/o11y-bench using host.docker.internal:8080/v1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"

BASE_URL="http://127.0.0.1:8080/v1"
MODEL="neutrino-2"
API_KEY="local"
LABEL=""
OUTPUT=""
K=1
TASKS="all"
MAX_STEPS=8
SAVE_TRAJ=""
RUN_DOCKER=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --k) K="$2"; shift 2 ;;
    --tasks) TASKS="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --save-traj) SAVE_TRAJ="$2"; shift 2 ;;
    --docker-o11y-bench) RUN_DOCKER=1; shift ;;
    -h|--help)
      sed -n '3,22p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$LABEL" ]]; then
  LABEL="${MODEL//\//_}"
fi
if [[ -z "$OUTPUT" ]]; then
  OUTPUT="${REPO_ROOT}/reports/${LABEL}.json"
fi

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: .venv not found at $PYTHON. Run ./scripts/setup_env.sh first." >&2
  exit 1
fi

if [[ "$RUN_DOCKER" -eq 1 ]]; then
  if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: docker CLI not found. Install Docker Desktop to run grafana/o11y-bench." >&2
    exit 1
  fi
  DOCKER_BASE_URL="${DOCKER_BASE_URL:-http://host.docker.internal:8080/v1}"
  O11Y_BENCH_DIR="${O11Y_BENCH_DIR:-${REPO_ROOT}/../o11y-bench}"
  if [[ ! -d "$O11Y_BENCH_DIR" ]]; then
    echo "NOTE: grafana/o11y-bench repo not found at ${O11Y_BENCH_DIR}."
    echo "To run live Docker o11y-bench against the Neutrino-2 gateway:"
    echo "  1. Start gateway: ./scripts/run_neutrino2.sh"
    echo "  2. Clone o11y-bench: git clone https://github.com/grafana/o11y-bench.git \"${O11Y_BENCH_DIR}\""
    echo "  3. Set OPENAI_BASE_URL=${DOCKER_BASE_URL} OPENAI_API_KEY=${API_KEY} OPENAI_MODEL=${MODEL}"
    echo "  4. Run the o11y-bench docker compose suite and verify dashboards/APIs with:"
    echo "     ${PYTHON} -c 'from neutrino_o11y.grading.live_stack_checks import LiveStackConfig, verify_live_stack_health; print(verify_live_stack_health(LiveStackConfig()))'"
    exit 1
  fi
  echo "Running grafana/o11y-bench against ${DOCKER_BASE_URL} (model=${MODEL})..."
  cd "$O11Y_BENCH_DIR"
  OPENAI_BASE_URL="$DOCKER_BASE_URL" \
  OPENAI_API_KEY="$API_KEY" \
  OPENAI_MODEL="$MODEL" \
  docker compose up --abort-on-container-exit
  exit 0
fi

CMD=(
  "$PYTHON" -m neutrino_o11y.grading.harness
  --base-url "$BASE_URL"
  --model "$MODEL"
  --api-key "$API_KEY"
  --label "$LABEL"
  --output "$OUTPUT"
  --k "$K"
  --tasks "$TASKS"
  --max-steps "$MAX_STEPS"
)
if [[ -n "$SAVE_TRAJ" ]]; then
  CMD+=(--save-trajectories "$SAVE_TRAJ")
fi

echo "Running deterministic offline o11y benchmark: label=${LABEL} model=${MODEL} url=${BASE_URL}"
exec "${CMD[@]}"
