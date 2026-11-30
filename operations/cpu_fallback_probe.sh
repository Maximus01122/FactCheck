#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
set -euo pipefail
cd /nfs/data8/fuchs/FactCheck
source scripts/cluster_env.sh
source scripts/stage_imports.sh
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
.venv/bin/python -u - <<'PY'
import json,os,time,resource
from pathlib import Path
import torch
from factcheck.config import load_config
from factcheck.io import read_jsonl,write_json
from factcheck.schema import Example
from factcheck.resources import resolve_models,resolved_spec
from factcheck.models import HFJudge
from factcheck.prompts import prompt_messages
from factcheck.verifiers.base import score_examples
from factcheck.runtime import environment
job=os.environ['SLURM_JOB_ID']
target=Path(f'artifacts/cluster/cpu-fallback-probe-{job}.json')
c=load_config('operations/cpu_fallback.yaml')
c.cache_path=f'artifacts/cluster/cpu-fallback-probe-{job}.sqlite'
examples=[Example.model_validate(x) for x in read_jsonl(Path('artifacts/readiness/examples.jsonl'))[:2]]
r={'job_id':job,'environment':environment(),'status':'initializing','stages':{},'examples':[e.id for e in examples],'precision':'bfloat16 for Qwen/MiniCheck/RefChecker/Similarity; original FP32 AlignScore'}
try:
 assert not torch.cuda.is_available()
 lock=resolve_models(c)
 print('START judge CPU BF16',flush=True)
 start=time.monotonic()
 judge=HFJudge(resolved_spec(c,lock,'judge'))
 try:
  out=judge.generate(prompt_messages(c.path(c.prompt).read_text(),examples[0],{},c.prompt_signal_scales,c.prompt_score_normalization))
  r['stages']['judge']={'elapsed_seconds':time.monotonic()-start,'output':out}
 finally: judge.close()
 print('DONE judge',r['stages']['judge']['elapsed_seconds'],flush=True)
 write_json(target,r)
 for name in ['minicheck','alignscore','refchecker','similarity']:
  print('START',name,flush=True); start=time.monotonic()
  signals,identities=score_examples(c,examples,lock,[name])
  assert all(signals[e.id][name].status!='error' for e in examples)
  r['stages'][name]={'elapsed_seconds':time.monotonic()-start,'signals':{e.id:signals[e.id][name].model_dump(mode='json') for e in examples},'identity':identities[name]}
  print('DONE',name,r['stages'][name]['elapsed_seconds'],flush=True)
  write_json(target,r)
 r['status']='passed'
except BaseException as exc:
 r.update(status='failed',error=repr(exc)); raise
finally:
 r['process_max_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 r['child_max_rss_kib']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
 write_json(target,r)
 print('PROBE',r['status'],flush=True)
PY
