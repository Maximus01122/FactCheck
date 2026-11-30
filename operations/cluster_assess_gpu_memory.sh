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
#SBATCH --mem=256M
set -euo pipefail
cd /nfs/data8/fuchs/FactCheck
python3 /nfs/data8/fuchs/factcheck-assess-gpu-memory.py --probe "${1:?Probe job required}" --apply
