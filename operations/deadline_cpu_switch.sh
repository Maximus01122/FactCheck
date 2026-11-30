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
#SBATCH --mem=2G
set -euo pipefail
cd /nfs/data8/fuchs/FactCheck
source scripts/cluster_env.sh
source scripts/stage_imports.sh
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
.venv/bin/python -u operations/deadline_cpu_switch.py
