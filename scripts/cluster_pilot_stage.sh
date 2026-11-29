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
#SBATCH --mem=24G

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Use Slurm, never the login node.' >&2; exit 2; }
cd -- "${SLURM_SUBMIT_DIR:?Submit from the project checkout}"
source scripts/cluster_env.sh
source scripts/stage_imports.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
stage="${1:?Stage required}"
receipt="${2:?Run receipt required}"
config=configs/cluster_pilot_1024.yaml
if [[ "$stage" == qa ]]; then
    export CUDA_VISIBLE_DEVICES=""
else
    .venv/bin/python - "$stage" <<'PY'
import sys, torch
assert torch.cuda.is_available(), 'No allocated CUDA GPU'
minimum = 7 if sys.argv[1] == 'small-signals' else 22
assert torch.cuda.get_device_properties(0).total_memory >= minimum * 1024**3, 'Insufficient allocated VRAM'
x = torch.ones((8, 8), device='cuda')
assert torch.isfinite(x @ x).all(), 'CUDA operation failed'
PY
fi
if [[ "$stage" == J0 ]]; then
    args=()
    if [[ -f "$receipt" ]]; then
        run="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["pilot_run"])' "$receipt")"
        args+=(--resume-run "$run")
    fi
    .venv/bin/factcheck --config "$config" pilot --stop-after judge_only --run-receipt "$receipt" "${args[@]}"
    exit
fi
run="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["pilot_run"])' "$receipt")"
case "$stage" in
    gpu-signals)
        .venv/bin/factcheck --config "$config" pilot-score --run "$run" --verifiers refchecker
        ;;
    small-signals)
        .venv/bin/factcheck --config "$config" pilot-score --run "$run" --verifiers minicheck alignscore entities similarity
        ;;
    qa)
        .venv/bin/factcheck --config "$config" pilot-score --run "$run" --verifiers qafacteval --shard-index "${SLURM_ARRAY_TASK_ID:?Array task required}" --num-shards 8
        ;;
    JE)
        .venv/bin/factcheck --config "$config" pilot --resume-run "$run" --use-signal-parts
        ;;
    *) echo 'Unknown pilot stage' >&2; exit 2 ;;
esac
