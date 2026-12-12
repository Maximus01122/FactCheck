#!/usr/bin/env bash
# One-shot FactCheck setup on Vast.ai (no Slurm). Run from project root.
set -euo pipefail
cd "$(dirname "$0")/.."
export FACTCHECK_PROJECT_ROOT="$PWD"
source scripts/cluster_env.sh

MAMBA="${FACTCHECK_MICROMAMBA:-/opt/miniforge3/condabin/mamba}"
if [[ ! -x "$MAMBA" ]]; then
  echo "mamba not found at $MAMBA" >&2
  exit 1
fi

python_runtime() {
  local version="$1"
  local runtime="${FACTCHECK_PROJECT_ROOT}/.runtimes/python${version//./}"
  if [[ ! -x "${runtime}/bin/python" ]]; then
  "$MAMBA" create --yes --no-rc -c conda-forge -p "$runtime" "python=$version" pip >&2
  fi
  printf '%s\n' "${runtime}/bin/python"
}

make_venv() {
  local python_bin="$1" target="$2" version
  "$python_bin" -m venv "$target"
  version="$("$python_bin" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  for name in python python3 "python${version}"; do
    ln -sfn "$python_bin" "${target}/bin/${name}"
  done
}

echo "== main venv (3.12) =="
MAIN_PY="${FACTCHECK_PYTHON:-/venv/main/bin/python}"
"$MAIN_PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
make_venv "$MAIN_PY" .venv
.venv/bin/python -m pip install --timeout 120 --upgrade pip
.venv/bin/python -m pip install --timeout 120 -e '.[models,train,test,workers]'
.venv/bin/python -m pip check
.venv/bin/python -m nltk.downloader -q -d "$NLTK_DATA" punkt_tab
.venv/bin/python -m pip freeze > artifacts/cluster/main-requirements.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, "cuda:", torch.cuda.is_available())'

echo "== minicheck venv =="
make_venv "$(python_runtime 3.12)" .venvs/minicheck
.venvs/minicheck/bin/python -m pip install --timeout 120 --upgrade pip
.venvs/minicheck/bin/python -m pip install --timeout 120 -r workers/minicheck-requirements.txt

echo "== alignscore venv (3.10) =="
make_venv "$(python_runtime 3.10)" .venvs/alignscore
.venvs/alignscore/bin/python -m pip install --timeout 120 --upgrade pip
.venvs/alignscore/bin/python -m pip install --timeout 120 -r workers/alignscore-requirements.txt
.venv/bin/python scripts/setup_workers.py alignscore

echo "== qafacteval venv (3.8) =="
QA_PY="$(python_runtime 3.8)"
make_venv "$QA_PY" .venvs/qafacteval
.venvs/qafacteval/bin/python -m pip install --timeout 120 'pip==23.3.2' 'setuptools==57.5.0' 'wheel==0.38.4' 'Cython==0.29.36' 'numpy==1.19.5'
.venvs/qafacteval/bin/python -m pip install --timeout 120 'torch==1.6.0+cpu' -f https://download.pytorch.org/whl/torch_stable.html
.venvs/qafacteval/bin/python -m pip install --timeout 120 -r workers/qafacteval-requirements.txt
.venvs/qafacteval/bin/python -m pip install --timeout 120 https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-2.2.5/en_core_web_sm-2.2.5.tar.gz
.venv/bin/python scripts/setup_workers.py qafacteval

echo "== vendor clones =="
.venv/bin/python scripts/setup_workers.py alignscore
.venv/bin/python scripts/setup_workers.py qafacteval --models

echo "== Hugging Face models (all verifiers) =="
.venv/bin/python scripts/download_models.py --config configs/vast.yaml

echo "== VitaminC thesis split (thesis_default) =="
.venv/bin/python scripts/build_vitaminc_split.py --profile thesis_default

echo "== benchmark bundle + prepare =="
.venv/bin/python scripts/build_benchmark_bundle.py \
  --spec data/benchmark_bundle_rq1.yaml \
  --output data/rq1_od_benchmarks.jsonl \
  --manifest data/rq1_od_benchmarks.manifest.json
.venv/bin/factcheck --config configs/vast.yaml prepare

echo "vast_setup complete"