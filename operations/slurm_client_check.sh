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
#SBATCH --mem=256M
set -euo pipefail
cd /nfs/data8/fuchs/FactCheck
export SLURM_CONF="$PWD/.cache/slurm-client/slurm.conf"
python3 -u - <<'PY'
import subprocess,json,os,datetime
from pathlib import Path
root=Path.cwd()
p=subprocess.run(['scontrol','show','job','1092025','-o'],text=True,capture_output=True,timeout=45)
assert p.returncode==0,p.stderr
assert 'JobId=1092025 ' in p.stdout and '(33284)' in p.stdout
child=subprocess.run(['sbatch','--parsable','--partition=minor','--qos=minor_student_prio','--gres=none','--cpus-per-task=1','--mem=256M','--time=00:01:00','--job-name=fc-slurm-client-child','--output=artifacts/cluster/slurm-client-child-%j.log','operations/slurm_client_child.sh'],text=True,capture_output=True,timeout=45)
assert child.returncode==0,child.stderr
job=child.stdout.strip().split(';')[0]
assert job.isdecimal()
r={'status':'passed','parent_job_id':os.environ['SLURM_JOB_ID'],'child_job_id':job,'node':os.environ['SLURMD_NODENAME'],'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scontrol_read_passed':True,'real_nested_sbatch_passed':True,'cancelled_jobs':[]}
(root/'artifacts/cluster/slurm_client_validation.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r),flush=True)
PY
