#!/usr/bin/env bash
# Qwen judge only: RAGTruth test with two labels (SUPPORTED / NOT SUPPORTED), conditions M0-M2.
# M1/M2 need the cached verifier features at artifacts/features/test.jsonl (+ .manifest.json).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster_env.sh

CONDITIONS="${CONDITIONS:-M0 M1 M2}"
mkdir -p artifacts/logs
for f in artifacts/data/test.jsonl; do
  [[ -s "$f" ]] || { echo "Missing $f (run vast_setup / prepare or copy artifacts/data)" >&2; exit 1; }
done
# shellcheck disable=SC2086
.venv/bin/factcheck --config configs/ragtruth_binary.yaml evaluate --split test \
  --conditions $CONDITIONS --datasets RAGTruth 2>&1 | tee -a artifacts/logs/ragtruth_binary.log
