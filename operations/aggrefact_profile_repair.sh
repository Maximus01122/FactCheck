#!/usr/bin/env bash
#
#SBATCH --job-name fc-dev-window-retry
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the FactCheck checkout}"
umask 077
source scripts/cluster_env.sh
source scripts/stage_imports.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u operations/aggrefact_profile_repair.py --run "$1"
