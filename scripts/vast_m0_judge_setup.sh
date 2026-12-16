#!/usr/bin/env bash
# Minimal Vast setup for Qwen judge evaluate only (no verifier workers).
set -euo pipefail
cd "$(dirname "$0")/.."
export FACTCHECK_PROJECT_ROOT="$PWD"
source scripts/cluster_env.sh

MAIN_PY="${FACTCHECK_PYTHON:-/venv/main/bin/python}"
if [[ ! -x "$MAIN_PY" ]]; then
  echo "MAIN_PY not found: $MAIN_PY" >&2
  exit 1
fi

if [[ ! -x .venv/bin/factcheck ]]; then
  echo "== main venv =="
  "$MAIN_PY" -m venv .venv
  .venv/bin/python -m pip install --timeout 120 --upgrade pip
  .venv/bin/python -m pip install --timeout 120 -e '.[models,train,test]'
  .venv/bin/python -m pip check
fi

echo "== judge weights =="
.venv/bin/python scripts/download_models.py --config configs/vast.yaml --keys judge

echo "vast_m0_judge_setup complete"