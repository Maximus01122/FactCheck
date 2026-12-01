#!/usr/bin/env bash
#
#SBATCH --job-name fc-dev-profile-report
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the FactCheck checkout}"
umask 077
source scripts/cluster_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run_dir="${1:?Specify the profiling run directory}"
stage="${2:?Specify setup or report}"
requirements=operations/aggrefact_profile_requirements.txt
packages="$run_dir/analysis_packages"
export PYTHONPATH="$packages${PYTHONPATH:+:$PYTHONPATH}"
case "$stage" in
  setup)
    (cd "$run_dir/inputs/wheelhouse"; sha256sum --check SHA256SUMS)
    if [[ ! -d "$packages" ]]; then
      tmp="$(mktemp -d "$run_dir/analysis-packages.stage.XXXXXX")"
      trap 'rm -rf -- "${tmp:?}"' EXIT
      .venv/bin/python -m pip --disable-pip-version-check install --no-index --no-deps \
        --find-links "$run_dir/inputs/wheelhouse" --target "$tmp" -r "$requirements"
      mv "$tmp" "$packages"
    fi
    .venv/bin/python -c 'import numpy, scipy, sklearn; print(numpy.__version__, scipy.__version__, sklearn.__version__)'
    ;;
  report)
    .venv/bin/python -u operations/aggrefact_profile_metrics.py \
      --run "$run_dir" --input "$run_dir/inputs" --output "$run_dir/analysis"
    ;;
  *) exit 2 ;;
esac
