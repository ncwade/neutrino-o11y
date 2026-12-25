#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/.venv/bin/activate"

MODEL="${NEUTRINO_MODEL:-neutrino-2}"
UPSTREAM_HOST="${NEUTRINO_UPSTREAM_HOST:-127.0.0.1}"
UPSTREAM_PORT="${NEUTRINO_UPSTREAM_PORT:-8000}"
PROXY_HOST="${NEUTRINO_PROXY_HOST:-0.0.0.0}"
PROXY_PORT="${NEUTRINO_PROXY_PORT:-8080}"
CTX="${NEUTRINO_CTX:-32k}"
KV="${NEUTRINO_KV:-auto}"
LOG_TRAJECTORIES="${NEUTRINO_TRAJECTORY_LOG:-}"

FERMION_PID=""
cleanup() {
  if [[ -n "$FERMION_PID" ]] && kill -0 "$FERMION_PID" 2>/dev/null; then
    echo "==> Stopping fermion server (pid=$FERMION_PID)..."
    kill "$FERMION_PID" 2>/dev/null || true
    wait "$FERMION_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "==> Starting fermion serve $MODEL on ${UPSTREAM_HOST}:${UPSTREAM_PORT} (ctx=$CTX, kv=$KV)..."
fermion serve "$MODEL" \
  --host "$UPSTREAM_HOST" \
  --port "$UPSTREAM_PORT" \
  --ctx "$CTX" \
  --kv "$KV" &
FERMION_PID=$!

echo "==> Waiting for upstream readiness..."
for i in $(seq 1 90); do
  if curl -sf "http://${UPSTREAM_HOST}:${UPSTREAM_PORT}/v1/models" >/dev/null 2>&1; then
    echo "==> Upstream ready after ${i}s."
    break
  fi
  if ! kill -0 "$FERMION_PID" 2>/dev/null; then
    echo "ERROR: fermion serve exited unexpectedly." >&2
    exit 1
  fi
  sleep 1
done

EXTRA_ARGS=()
if [[ -n "$LOG_TRAJECTORIES" ]]; then
  EXTRA_ARGS+=(--log-trajectories "$LOG_TRAJECTORIES")
fi

echo "==> Starting Observability RAG Gateway proxy on ${PROXY_HOST}:${PROXY_PORT} -> http://${UPSTREAM_HOST}:${UPSTREAM_PORT}/v1"
exec python -m neutrino_o11y.gateway.proxy \
  --host "$PROXY_HOST" \
  --port "$PROXY_PORT" \
  --upstream "http://${UPSTREAM_HOST}:${UPSTREAM_PORT}/v1" \
  "${EXTRA_ARGS[@]}"
