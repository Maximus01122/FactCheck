#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=major
#SBATCH --qos=major_student
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
set -eu
cd /nfs/data8/fuchs/FactCheck
source scripts/cluster_env.sh
source scripts/stage_imports.sh
.venv/bin/python -u - <<'PY'
import os,json,subprocess,sys,ctypes,glob
from pathlib import Path
r={'job_id':os.environ['SLURM_JOB_ID'],'environment':{k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','SLURM_JOB_GPUS','SLURM_STEP_GPUS','LD_LIBRARY_PATH','CUDA_HOME','LD_PRELOAD']},'devices':glob.glob('/dev/nvidia*')}
p=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,compute_mode','--format=csv,noheader'],text=True,capture_output=True,timeout=20)
r['nvml']={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
code="import torch,json; print(json.dumps({'version':torch.__version__,'available':torch.cuda.is_available(),'count':torch.cuda.device_count()})); x=torch.ones((4,4),device='cuda'); print(x@x)"
r['attempts']={}
for name,python in [('original','.venv/bin/python'),('legacy_alignscore','.venvs/alignscore/bin/python')]:
 p=subprocess.run([python,'-u','-c',code],capture_output=True,text=True,timeout=55)
 r['attempts'][name]={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr[-2600:]}
# A UUID retry is allowed only if NVML exposes exactly one GPU and it is the Slurm GPU index.
lines=[line for line in r['nvml']['stdout'].splitlines() if line.strip()]
if len(lines)==1:
 index,uuid,*_= [s.strip() for s in lines[0].split(',')]
 if os.environ.get('SLURM_JOB_GPUS')==index:
  env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=uuid
  p=subprocess.run(['.venv/bin/python','-u','-c',code],env=env,capture_output=True,text=True,timeout=55)
  r['attempts']['same_allocated_gpu_by_uuid']={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr[-2600:]}
Path(f'artifacts/cluster/gpu-diagnose-{r["job_id"]}.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2),flush=True)
PY
