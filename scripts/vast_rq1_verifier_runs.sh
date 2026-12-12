#!/usr/bin/env bash
# RQ1 Part I: freeze all seven verifier signals (M1 panel) for every prepared split.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster_env.sh
LOG_DIR="${FACTCHECK_PROJECT_ROOT}/artifacts/vast_rq1_logs"
mkdir -p "$LOG_DIR"
CONFIG=configs/vast.yaml
CONDITIONS=(M1)
SPLITS=(train validation development test)

for split in "${SPLITS[@]}"; do
  count="$(wc -l < "artifacts/data/${split}.jsonl" 2>/dev/null || echo 0)"
  if [[ "$count" -eq 0 ]]; then
    echo "skip empty split: $split" | tee -a "$LOG_DIR/master.log"
    continue
  fi
  for cond in "${CONDITIONS[@]}"; do
    tag="${split}_${cond}"
    log="$LOG_DIR/score_${tag}.log"
    echo "=== score $split $cond ($count examples) ===" | tee -a "$LOG_DIR/master.log"
    .venv/bin/factcheck --config "$CONFIG" score --split "$split" --conditions "$cond" 2>&1 | tee -a "$log"
  done
done
echo "rq1_verifier_runs complete" | tee -a "$LOG_DIR/master.log"