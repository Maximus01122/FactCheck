#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
set -euo pipefail
printf 'Owned Slurm client validation child: %s on %s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME"
