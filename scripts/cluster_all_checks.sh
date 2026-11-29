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
export HF_HUB_DISABLE_XET=1
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.get_device_properties(0).total_memory >= 22 * 1024**3; print(torch.__version__, torch.version.cuda)'
.venv/bin/python scripts/check_readiness.py --config configs/cluster.yaml --judge J0
for verifier in minicheck alignscore qafacteval refchecker entities similarity; do
    .venv/bin/python scripts/check_readiness.py --config configs/cluster.yaml --verifier "$verifier"
done
.venv/bin/python scripts/check_readiness.py --config configs/cluster.yaml --assemble
.venv/bin/python scripts/check_readiness.py --config configs/cluster.yaml --judge JE
