#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=minor
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this script with sbatch or srun; do not execute on the login node." >&2
    exit 2
fi
# Slurm executes a spooled copy: SLURM_SUBMIT_DIR must be the Git project directory.
cd -- "${SLURM_SUBMIT_DIR:?Submit from the FactCheck checkout}"
source scripts/cluster_env.sh
python_runtime() {
    local version="$1" candidate="$2" runtime
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import ensurepip' 2>/dev/null; then
        command -v "$candidate"
        return
    fi
    runtime="${FACTCHECK_PROJECT_ROOT}/.runtimes/python${version//./}"
    if [[ ! -x "${runtime}/bin/python" ]]; then
        "${FACTCHECK_MICROMAMBA:-${FACTCHECK_PROJECT_ROOT}/.runtimes/bin/micromamba}" create --yes --no-rc -c conda-forge -p "$runtime" "python=$version" pip >&2
    fi
    printf '%s\n' "${runtime}/bin/python"
}
mode="${1:-main}"
make_venv() {
    local python_bin="$1" target="$2" version
    "$python_bin" -m venv "$target"
    version="$("$python_bin" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    # venv preserves old executable symlinks in a pre-existing partial environment.
    # All aliases must use the interpreter matching pyvenv.cfg and its standard library.
    for name in python python3 "python${version}"; do
        ln -sfn "$python_bin" "${target}/bin/${name}"
    done
    "${target}/bin/python" -c 'import sys,ctypes,ssl; print("Verified venv:",sys.version,sys.base_prefix)'
}
case "$mode" in
    main)
        python_bin="$(python_runtime 3.12 "${FACTCHECK_PYTHON:-python3.12}")"
        "$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
        make_venv "$python_bin" .venv
        .venv/bin/python -m pip install --timeout 120 --upgrade pip
        .venv/bin/python -m pip install --timeout 120 -e '.[models,train,test,workers]'
        .venv/bin/python -m pip check
        .venv/bin/python -m nltk.downloader -q -d "$NLTK_DATA" punkt_tab
        .venv/bin/python -m pip freeze > artifacts/cluster/main-requirements.txt
        .venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, "GPU available:", torch.cuda.is_available())'
        ;;
    minicheck)
        python_bin="$(python_runtime 3.12 "${FACTCHECK_PYTHON:-python3.12}")"
        make_venv "$python_bin" .venvs/minicheck
        .venvs/minicheck/bin/python -m pip install --timeout 120 --upgrade pip
        .venvs/minicheck/bin/python -m pip install --timeout 120 -r workers/minicheck-requirements.txt
        .venvs/minicheck/bin/python -m pip check
        .venvs/minicheck/bin/python -m pip freeze > artifacts/cluster/minicheck-requirements.txt
        ;;
    alignscore)
        python_bin="$(python_runtime 3.10 "${FACTCHECK_LEGACY_PYTHON:-python3.10}")"
        "$python_bin" -c 'import sys; assert sys.version_info[:2] in ((3, 10), (3, 11)), sys.version'
        make_venv "$python_bin" .venvs/alignscore
        .venvs/alignscore/bin/python -m pip install --timeout 120 --upgrade pip
        .venvs/alignscore/bin/python -m pip install --timeout 120 -r workers/alignscore-requirements.txt
        .venv/bin/python scripts/setup_workers.py alignscore
        .venvs/alignscore/bin/python -m pip check
        .venvs/alignscore/bin/python -m pip freeze > artifacts/cluster/alignscore-requirements.txt
        ;;
    prepare)
        .venv/bin/factcheck --config configs/cluster.yaml prepare
        .venv/bin/python scripts/check_readiness.py --config configs/cluster.yaml --prepare
        ;;
    models)
        shift
        .venv/bin/python scripts/download_models.py --config configs/cluster.yaml "$@"
        ;;
    qa-models)
        .venv/bin/python scripts/setup_workers.py qafacteval --models
        ;;
    qafacteval)
        python_bin="$(python_runtime 3.8 "${FACTCHECK_QA_PYTHON:-python3.8}")"
        make_venv "$python_bin" .venvs/qafacteval
        .venvs/qafacteval/bin/python -m pip install --timeout 120 'pip==23.3.2' 'setuptools==57.5.0' 'wheel==0.38.4' 'Cython==0.29.36' 'numpy==1.19.5'
        .venvs/qafacteval/bin/python -m pip install --timeout 120 'torch==1.6.0+cpu' -f https://download.pytorch.org/whl/torch_stable.html
        .venvs/qafacteval/bin/python -m pip install --timeout 120 -r workers/qafacteval-requirements.txt
        .venvs/qafacteval/bin/python -m pip install --timeout 120 https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-2.2.5/en_core_web_sm-2.2.5.tar.gz
        .venv/bin/python scripts/setup_workers.py qafacteval
        .venvs/qafacteval/bin/python -m pip check
        .venvs/qafacteval/bin/python -m pip freeze > artifacts/cluster/qafacteval-requirements.txt
        ;;
    *) echo "Modes: main, minicheck, alignscore, qafacteval, prepare, models [--keys KEY ...], qa-models" >&2; exit 2 ;;
esac
