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
source scripts/stage_imports.sh
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
.venv/bin/python -u - <<'PY'
import importlib.util,json,tempfile,types
from pathlib import Path
from factcheck.config import load_config
from factcheck.io import write_json,file_hash
root=Path.cwd()
spec=importlib.util.spec_from_file_location('fallback',root/'operations/cpu_fallback.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
original=load_config('configs/cluster_pilot_1024.yaml')
cpu=load_config('operations/cpu_fallback.yaml')
hybrid=load_config('operations/judge_only_cpu_fallback.yaml')
m.compatible_method(original,cpu); m.compatible_method(original,hybrid)
for change in [{'seed':123},{'prompt':'prompts/another.txt'}]:
 try: m.compatible_method(original,cpu.model_copy(update=change))
 except ValueError: pass
 else: raise AssertionError('Method change was accepted')
with tempfile.TemporaryDirectory(prefix='cpu-import-validation-',dir=root/'artifacts/cluster') as folder:
 dest=Path(folder)
 write_json(dest/'manifest.json',{'identity':'temporary-transport-validation'})
 m.import_parts(cpu,dest,['entities','qafacteval'])
 receipts=list((dest/'signal_parts').glob('*.manifest.json'))
 assert any(json.loads(p.read_text())['verifier']=='entities' for p in receipts)
 for p in receipts:
  obj=json.loads(p.read_text()); source=Path(obj['imported_from']['original_receipt'])
  assert file_hash(source)==obj['imported_from']['receipt_sha256']
  assert obj['pilot_identity']=='temporary-transport-validation'
  assert obj['identity']==json.loads(source.read_text())['identity']
  assert file_hash(dest/'imported_original_receipts'/p.name)==file_hash(source)
 imported=[p.name for p in receipts]
spec=importlib.util.spec_from_file_location('dispatcher',root/'operations/deadline_cpu_switch.py')
d=importlib.util.module_from_spec(spec); spec.loader.exec_module(d)
name,command=d.JOBS['1092025']
def raw(uid=33284,jobname=name,cmd=command):
 return f'JobId=1092025 JobName={jobname} UserId=fuchs({uid}) JobState=PENDING Command={cmd}'
for kwargs,allowed in [({},True),({'uid':42},False),({'jobname':'someone-else'},False),({'cmd':'/other/script'},False)]:
 d.run=lambda *a,**k: types.SimpleNamespace(returncode=0,stdout=raw(**kwargs),stderr='')
 try: d.job('1092025')
 except RuntimeError:
  assert not allowed
 else:
  assert allowed
write_json(root/'artifacts/cluster/cpu_fallback_validation.json',{
 'status':'passed','method_change_rejection':True,'owner_name_command_gates':True,
 'imported_real_parts':imported,'producer_identity_unchanged':True,
 'cpu_config_sha256':file_hash(root/'operations/cpu_fallback.yaml'),
 'dispatcher_sha256':file_hash(root/'operations/deadline_cpu_switch.py'),
 'models_run':False})
print('CPU fallback method, ownership and real receipt transport validation passed',flush=True)
PY
