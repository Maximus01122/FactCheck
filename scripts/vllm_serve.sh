#!/usr/bin/env bash
# Start the vLLM server for the judge configured in CONFIG (model id + pinned revision from the config).
#   bash scripts/vllm_serve.sh                       # foreground
#   nohup bash scripts/vllm_serve.sh > artifacts/logs/vllm.log 2>&1 &
# Env: CONFIG (default configs/ragtruth_binary.yaml), PORT (8000), MAX_MODEL_LEN (24576, = judge.max_input_tokens
#      + max_new_tokens rounded up), GPU_UTIL (0.90), ADAPTER (LoRA adapter dir; served as model "judge").
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster_env.sh

CONFIG="${CONFIG:-configs/ragtruth_binary.yaml}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.90}"
read -r MODEL REVISION DEFAULT_LEN < <(.venv/bin/python - "$CONFIG" <<'PY'
import sys
from factcheck.config import load_config
j = load_config(sys.argv[1]).judge
print(j.id, j.revision, j.max_input_tokens + j.max_new_tokens)
PY
)
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEFAULT_LEN}"
ARGS=(--revision "$REVISION" --port "$PORT" --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization "$GPU_UTIL" --enable-prefix-caching --dtype bfloat16 --seed 20261129)
if [[ -n "${ADAPTER:-}" ]]; then
  ARGS+=(--enable-lora --lora-modules "judge=${ADAPTER}")
fi
echo "serving $MODEL@$REVISION on :$PORT (max_model_len=$MAX_MODEL_LEN)"
exec .venvs/vllm/bin/vllm serve "$MODEL" "${ARGS[@]}"
