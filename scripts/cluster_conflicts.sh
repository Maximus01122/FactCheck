#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

# Submit with --gres=none: this postprocessing needs no model inference or GPU.
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Use sbatch/srun, never the login node.' >&2; exit 2; }
cd -- "${SLURM_SUBMIT_DIR:?Submit from the FactCheck checkout}"
source scripts/cluster_env.sh
.venv/bin/factcheck --config configs/cluster.yaml analyze-conflicts --run "${1:?Pilot run directory required}"
