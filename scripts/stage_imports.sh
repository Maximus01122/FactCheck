#!/usr/bin/env bash
# Source after cluster_env.sh, inside a Slurm allocation. Pure Python files only.
# Transformers discovers thousands of model modules; local reads avoid NFS metadata stalls.
factcheck_import_wheel="${FACTCHECK_PROJECT_ROOT}/artifacts/runtime/transformers-5.24.1-py3-none-any.whl"
if [[ -n "${SLURM_JOB_ID:-}" && -f "$factcheck_import_wheel" && -z "${FACTCHECK_IMPORT_DIR:-}" ]]; then
    FACTCHECK_IMPORT_DIR="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/factcheck-imports.${SLURM_JOB_ID}.XXXXXX")"
    export FACTCHECK_IMPORT_DIR
    if command -v unzip >/dev/null; then
        unzip -q "$factcheck_import_wheel" -d "$FACTCHECK_IMPORT_DIR"
    else
        .venv/bin/python -m zipfile -e "$factcheck_import_wheel" "$FACTCHECK_IMPORT_DIR"
    fi
    export FACTCHECK_IMPORT_BUNDLE_SHA256="$(sha256sum "$factcheck_import_wheel" | cut -d ' ' -f 1)"
    export FACTCHECK_ORIGINAL_PYTHONPATH="${PYTHONPATH-}"
    export PYTHONPATH="${FACTCHECK_IMPORT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
    trap 'rm -rf -- "${FACTCHECK_IMPORT_DIR:?}"' EXIT
fi
