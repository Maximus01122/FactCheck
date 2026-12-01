#!/usr/bin/env bash
#
#SBATCH --job-name fc-dev-judge-9b
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=major
#SBATCH --qos=major_student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the FactCheck checkout}"
umask 077
source scripts/cluster_env.sh
source scripts/stage_imports.sh
.venv/bin/python -u operations/aggrefact_judge.py "$@"
