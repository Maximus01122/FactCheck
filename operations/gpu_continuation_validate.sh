#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
set -euo pipefail
cd /nfs/data8/fuchs/FactCheck
source scripts/cluster_env.sh
# Avoid inherited node-local import directories when this check is nested.
if [[ -n "${FACTCHECK_IMPORT_DIR:-}" ]]; then
    export PYTHONPATH="${FACTCHECK_ORIGINAL_PYTHONPATH-}"
    unset FACTCHECK_IMPORT_DIR FACTCHECK_IMPORT_BUNDLE_SHA256 FACTCHECK_ORIGINAL_PYTHONPATH
fi
source scripts/stage_imports.sh
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
.venv/bin/python operations/test_gpu_continuation_data.py
.venv/bin/python -u - <<'PY'
import json,tempfile
from pathlib import Path
from factcheck.config import load_config
from factcheck.data import load_examples
from factcheck.io import write_json,write_jsonl,file_hash
from factcheck.resources import resolve_models
from factcheck.verifiers.base import signal_identity,load_features
from factcheck.verifiers.units import sentences
from factcheck.io import digest
root=Path.cwd()
c=load_config('operations/gpu_continuation.yaml')
raw=c.model_dump(mode='json')
raw['name']='fixture_frozen_transport_validation'
raw['verifiers']['refchecker']={'backend':'frozen_refchecker_outputs','enabled':True,'models':{},'options':{'producer_ledger_sha256':'fixture-only'}}
with tempfile.TemporaryDirectory(prefix='gpu-transport-test-',dir=root/'artifacts/cluster') as folder:
 folder=Path(folder);config_path=folder/'config.json';write_json(config_path,raw)
 cfg=load_config(config_path);lock=resolve_models(cfg)
 examples=load_examples(cfg,'pilot_evaluation')[:2]
 identity=signal_identity(cfg,lock,'refchecker',{'kind':'fixture-only'})
 rows=[{'example_id':e.id,'input_hash':digest({'input':e.judge_input(),'sentences':sentences(e)}),'signals':{'refchecker':{'name':'refchecker','status':'ok','score':0.5,'semantics':'test fixture; never a pilot score'}}} for e in examples]
 path=folder/'features.jsonl';write_jsonl(path,rows)
 write_json(path.with_suffix('.manifest.json'),{'sha256':file_hash(path),'identities':{'refchecker':identity},'example_ids':[e.id for e in examples]})
 values,_=load_features(cfg,'pilot_evaluation',examples,lock,['refchecker'],path)
 assert all(values[e.id]['refchecker'].score==0.5 for e in examples)
 rows[0]['signals']['refchecker']['score']=0.1;write_jsonl(path,rows)
 try:load_features(cfg,'pilot_evaluation',examples,lock,['refchecker'],path)
 except ValueError:pass
 else:raise AssertionError('Changed frozen feature was accepted')
write_json(root/'artifacts/cluster/gpu_continuation_validation.json',{'status':'passed','lossless_merge_tests':6,'frozen_backend_load_verified':True,'changed_feature_rejected':True,'model_inference':False})
print('GPU continuation transport and strict loader validation passed',flush=True)
PY
