#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${REPO_ROOT}/local-engine/.venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  PYTHON_BIN="$(command -v python3)"
fi
export ADC_ENGINE_HOST="127.0.0.1"
export ADC_ENGINE_PORT="8765"
echo "Starting ADC Trafficking Studio Local Computational Engine on http://127.0.0.1:8765 (localhost only)"
exec "${PYTHON_BIN}" "${REPO_ROOT}/local-engine/api/main.py"
