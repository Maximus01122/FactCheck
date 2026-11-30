#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=major
#SBATCH --qos=major_student
#SBATCH --cpus-per-task=4
#SBATCH --mem=7G
set -euo pipefail
cd /nfs/data8/fuchs/FactCheck
# Nested sbatch must not reuse a parent job's node-local import directory.
if [[ -n "${FACTCHECK_IMPORT_DIR:-}" ]]; then
    export PYTHONPATH="${FACTCHECK_ORIGINAL_PYTHONPATH-}"
    unset FACTCHECK_IMPORT_DIR FACTCHECK_IMPORT_BUNDLE_SHA256 FACTCHECK_ORIGINAL_PYTHONPATH
fi
source scripts/cluster_env.sh
source scripts/stage_imports.sh
export SLURM_CONF="$PWD/.cache/slurm-client/slurm.conf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
stage="${1:?Stage required}"
shift
if [[ "$stage" != run ]]; then export CUDA_VISIBLE_DEVICES=""; fi
.venv/bin/python -u operations/gpu_continuation.py "$stage" "$@"
