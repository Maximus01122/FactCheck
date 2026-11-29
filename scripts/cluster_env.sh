#!/usr/bin/env bash
# Source inside a Slurm job; all generated files stay beside the Git checkout.
FACTCHECK_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export FACTCHECK_PROJECT_ROOT
export HF_HOME="${FACTCHECK_HF_HOME:-${FACTCHECK_PROJECT_ROOT}/.cache/huggingface}"
export XDG_CACHE_HOME="${FACTCHECK_PROJECT_ROOT}/.cache"
export XDG_CONFIG_HOME="${FACTCHECK_PROJECT_ROOT}/.cache/config"
export ALLENNLP_CACHE_ROOT="${FACTCHECK_PROJECT_ROOT}/.cache/allennlp"
export TORCH_HOME="${FACTCHECK_PROJECT_ROOT}/.cache/torch"
export TRITON_CACHE_DIR="${FACTCHECK_PROJECT_ROOT}/.cache/triton"
export CUDA_CACHE_PATH="${FACTCHECK_PROJECT_ROOT}/.cache/cuda"
export NLTK_DATA="${FACTCHECK_PROJECT_ROOT}/.cache/nltk"
export MPLCONFIGDIR="${FACTCHECK_PROJECT_ROOT}/.cache/matplotlib"
export PIP_CACHE_DIR="${FACTCHECK_PROJECT_ROOT}/.cache/pip"
export MAMBA_ROOT_PREFIX="${FACTCHECK_PROJECT_ROOT}/.cache/mamba"
export TMPDIR="${FACTCHECK_PROJECT_ROOT}/.cache/tmp"
export PYTHONHASHSEED=20261129
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR" "${FACTCHECK_PROJECT_ROOT}/artifacts/cluster"
cd -- "$FACTCHECK_PROJECT_ROOT"
