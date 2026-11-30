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
import json, os, subprocess, sys, datetime
from pathlib import Path
r={'job_id':os.environ['SLURM_JOB_ID'],'node':os.environ.get('SLURMD_NODENAME'),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'failed'}
try:
 p=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],capture_output=True,text=True,timeout=25)
 r['nvidia_smi']={'exitcode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
 print(json.dumps(r['nvidia_smi']),flush=True)
 if p.returncode: raise RuntimeError('nvidia-smi did not find a healthy GPU')
 import torch
 r['torch_version']=torch.__version__
 r['torch_cuda']=torch.version.cuda
 r['available']=torch.cuda.is_available()
 r['device']=torch.cuda.get_device_name(0)
 r['native_bf16']=torch.cuda.is_bf16_supported(including_emulation=False)
 x=torch.ones((16,16),device='cuda',dtype=torch.bfloat16)
 assert torch.isfinite(x@x).all()
 r['status']='passed'
except Exception as exc:
 r['error']=repr(exc)
finally:
 Path(f'artifacts/cluster/gpu-health-{r["job_id"]}.json').write_text(json.dumps(r,indent=2)+'\n')
 print(json.dumps(r),flush=True)
sys.exit(0 if r['status']=='passed' else 1)
PY
