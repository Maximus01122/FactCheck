#!/usr/bin/env bash
# Install vLLM into its own venv (.venvs/vllm). It brings its own torch, so the main .venv (and with it the
# verifier feature identities, which hash the installed packages) stays untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster_env.sh

MAIN_PY="${FACTCHECK_PYTHON:-/venv/main/bin/python}"
[[ -x "$MAIN_PY" ]] || MAIN_PY="$(command -v python3)"
if [[ ! -x .venvs/vllm/bin/vllm ]]; then
  "$MAIN_PY" -m venv .venvs/vllm
  .venvs/vllm/bin/python -m pip install --timeout 120 --upgrade pip uv
  # The default vLLM wheel is built for CUDA 13 (driver >= 580; check `nvidia-smi`). Do not use
  # --torch-backend=auto: it picked a CPU torch on Vast. Set TORCH_BACKEND (e.g. cu130) to override.
  .venvs/vllm/bin/uv pip install --python .venvs/vllm/bin/python vllm ${TORCH_BACKEND:+--torch-backend=$TORCH_BACKEND}
fi
.venvs/vllm/bin/python -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.cuda.is_available()); assert torch.cuda.is_available(), "torch without CUDA"'
echo "vast_vllm_setup complete"
