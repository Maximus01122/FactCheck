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
mode="${1:-main}"
case "$mode" in
    main)
        python_bin="${FACTCHECK_PYTHON:-python3.12}"
        "$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
        "$python_bin" -m venv .venv
        .venv/bin/python -m pip install --timeout 120 --upgrade pip
        .venv/bin/python -m pip install --timeout 120 -e '.[models,train,test,workers]'
        .venv/bin/python -m pip check
        .venv/bin/python -m pip freeze > artifacts/cluster/main-requirements.txt
        .venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
        ;;
    alignscore)
        python_bin="${FACTCHECK_LEGACY_PYTHON:-python3.10}"
        "$python_bin" -c 'import sys; assert sys.version_info[:2] in ((3, 10), (3, 11)), sys.version'
        "$python_bin" -m venv .venvs/alignscore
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
    *) echo "Modes: main, alignscore, prepare, models [--keys KEY ...], qa-models" >&2; exit 2 ;;
esac
