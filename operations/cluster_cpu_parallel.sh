#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

# Submit with --gres=none --array=0-8%4 --time=12:00:00.
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || exit 2
cd -- "${SLURM_SUBMIT_DIR:?Submit from the original project checkout}"
source scripts/cluster_env.sh
source scripts/stage_imports.sh
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
receipt="${1:?Original pilot run receipt required}"
run="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["pilot_run"])' "$receipt")"
index="${SLURM_ARRAY_TASK_ID:?Array task required}"
if (( index == 0 )); then
    name=entities
    shard=0
    count=1
else
    name=qafacteval
    shard=$((index - 1))
    count=8
fi
printf 'CPU signal %s, shard %s/%s; original pilot %s\n' "$name" "$shard" "$count" "$run"
.venv/bin/python operations/parallel_cpu.py --config configs/cluster_pilot_1024.yaml --run "$run" --verifier "$name" --shard-index "$shard" --num-shards "$count"
