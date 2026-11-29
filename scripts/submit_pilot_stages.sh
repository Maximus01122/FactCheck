#!/usr/bin/env bash
# Submit from the login node; every model/analysis computation runs under Slurm.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
folder="artifacts/pilot_launch/${stamp}"
mkdir -p "$folder"
receipt="${folder}/run.json"
jobs="${folder}/jobs.tsv"
touch "$jobs"
stage=scripts/cluster_pilot_stage.sh
prerequisites=()
if [[ -n "${FACTCHECK_PILOT_DEPENDENCY:-}" ]]; then
    [[ "$FACTCHECK_PILOT_DEPENDENCY" =~ ^[0-9:]+$ ]] || exit 2
    prerequisites+=(--dependency="afterok:${FACTCHECK_PILOT_DEPENDENCY}")
fi
major=(--partition=major --qos=major_student --gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=4 --mem=24G --time=04:00:00)
minor=(--partition=minor --qos=minor_student_prio --exclude= --cpus-per-task=2)
j0="$(sbatch --parsable --job-name=fc-pilot-J0 "${major[@]}" "${prerequisites[@]}" --output="${folder}/J0-%j.log" "$stage" J0 "$receipt")"
printf 'J0\t%s\n' "$j0" >> "$jobs"
ref="$(sbatch --parsable --job-name=fc-pilot-ref "${major[@]}" --dependency="afterok:${j0}" --output="${folder}/ref-%j.log" "$stage" gpu-signals "$receipt")"
printf 'refchecker\t%s\n' "$ref" >> "$jobs"
small="$(sbatch --parsable --job-name=fc-pilot-small "${minor[@]}" --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --mem=12G --time=04:00:00 --dependency="afterok:${j0}" --output="${folder}/small-%j.log" "$stage" small-signals "$receipt")"
printf 'small_signals\t%s\n' "$small" >> "$jobs"
qa="$(sbatch --parsable --job-name=fc-pilot-qa "${minor[@]}" --gres=none --mem=8G --time=12:00:00 --array=0-7%4 --dependency="afterok:${j0}" --output="${folder}/qa-%A_%a.log" "$stage" qa "$receipt")"
printf 'qafacteval_array\t%s\n' "$qa" >> "$jobs"
je="$(sbatch --parsable --job-name=fc-pilot-JE "${major[@]}" --dependency="afterok:${ref}:${small}:${qa}" --output="${folder}/JE-%j.log" "$stage" JE "$receipt")"
printf 'JE\t%s\n' "$je" >> "$jobs"
python3 - "$folder" "${FACTCHECK_PILOT_DEPENDENCY:-}" <<'PY'
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
folder = Path(sys.argv[1])
config = Path('configs/cluster_pilot_1024.yaml')
jobs = dict(line.split('\t') for line in (folder/'jobs.tsv').read_text().splitlines())
record = {'created_at': datetime.now(timezone.utc).isoformat(), 'config': str(config), 'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(), 'run_receipt': str(folder/'run.json'), 'jobs': jobs, 'prerequisite_jobs': sys.argv[2], 'sample_size': 1000, 'max_new_tokens_both_conditions': 1024, 'qa_shards': 8, 'max_concurrent_qa': 4}
(folder/'submission.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record, indent=2))
PY
