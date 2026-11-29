#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=major
#SBATCH --qos=major_student
#SBATCH --exclude=worker-8,worker-10
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Use sbatch/srun, never the login node.' >&2; exit 2; }
cd -- "${SLURM_SUBMIT_DIR:?Submit from the FactCheck checkout}"
source scripts/cluster_env.sh
source scripts/stage_imports.sh
if [[ ! -f artifacts/readiness/report.json ]]; then
    echo 'Complete the real ten-example readiness checks before starting the pilot.' >&2
    exit 2
fi
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import torch
report = json.loads(Path('artifacts/readiness/report.json').read_text())
assert report['status'] == 'passed', 'Real verifier readiness checks did not pass'
assert torch.cuda.is_available(), 'No allocated CUDA GPU is accessible'
assert torch.cuda.get_device_properties(0).total_memory >= 22 * 1024**3, 'Use a GPU with at least 24 GB'
PY
.venv/bin/factcheck --config configs/cluster.yaml pilot "$@"
