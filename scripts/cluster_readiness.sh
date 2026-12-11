#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=minor
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this script with sbatch or srun; do not execute on the login node." >&2
    exit 2
fi
cd -- "${SLURM_SUBMIT_DIR:?Submit from the FactCheck checkout}"
source scripts/cluster_env.sh
source scripts/stage_imports.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
case "${1:-}" in
    minicheck|alignscore|qafacteval|refchecker|entities|similarity|lynx)
        .venv/bin/python scripts/check_readiness.py --config configs/cluster.yaml --verifier "$1"
        ;;
    assemble)
        .venv/bin/python scripts/check_readiness.py --config configs/cluster.yaml --assemble
        ;;
    *) echo "Pass one verifier name or assemble. Each verifier processes the same ten real dev examples." >&2; exit 2 ;;
esac
