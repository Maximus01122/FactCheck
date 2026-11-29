#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=minor
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Use sbatch/srun, never the login node.' >&2; exit 2; }
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 --version
for executable in python3.12 python3.11 python3.10 python3.8 apptainer singularity docker; do
    command -v "$executable" || true
done
ls -l /opt/micromamba/bin
python3 -m venv --help >/dev/null
