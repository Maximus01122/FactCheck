#!/usr/bin/env bash
#
#SBATCH --job-name fc-dev-signals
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
input_dir="$1"
run_dir="$2"
cohort="$3"
shards="$4"
shift 4
.venv/bin/python -u operations/aggrefact_profile_score.py --input "$input_dir" --run "$run_dir" \
    --cohort "$cohort" --shards "$shards" --shard "${SLURM_ARRAY_TASK_ID:-0}" --verifier "$@"
