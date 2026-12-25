#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/opt/homebrew/bin/python3.14}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: Python 3.10-3.14 binary not found at $PYTHON_BIN" >&2
  echo "Set PYTHON_BIN=/path/to/python3.14 and retry." >&2
  exit 1
fi

echo "==> Creating .venv with $PYTHON_BIN ($($PYTHON_BIN --version))"
"$PYTHON_BIN" -m venv "$REPO_ROOT/.venv"
source "$REPO_ROOT/.venv/bin/activate"

python -m pip install --upgrade pip
pip install \
  fermion-research \
  mlx-lm \
  fastapi \
  "uvicorn[standard]" \
  httpx \
  pydantic \
  pyyaml \
  mcp \
  promql-parser \
  pytest \
  pytest-asyncio

pip install -e "$REPO_ROOT" --no-build-isolation --no-deps

echo "==> Verifying installation"
fermion --version
python -c "import mlx_lm, fastapi, uvicorn, httpx, pydantic, yaml, mcp, promql_parser; print('ALL_IMPORTS_OK')"
echo "==> Done. Activate with: source $REPO_ROOT/.venv/bin/activate"
