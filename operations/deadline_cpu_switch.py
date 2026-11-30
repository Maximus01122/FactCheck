#!/usr/bin/env python3
"""Cluster-side, one-shot deadline dispatcher. No model computation on login nodes."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT=Path('/nfs/data8/fuchs/FactCheck')
FOLDER=ROOT/'artifacts/pilot_launch/20261129T223512Z'
ACTIVATION=FOLDER/'cpu_deadline_activation.json'
UID=33284
JOBS={
 '1092025':('fc-pilot-ref',str(ROOT/'scripts/cluster_pilot_stage.sh')),
 '1092027':('fc-pilot-JE',str(ROOT/'scripts/cluster_pilot_stage.sh')),
 '1092067':('fc-gpu-memprobe','/nfs/data8/fuchs/factcheck-gpu-verifier-memory-probe.sh'),
 '1092068':('fc-gpu-mem-assess','/nfs/data8/fuchs/factcheck-assess-gpu-memory.sh'),
}

def run(args,check=True):
 p=subprocess.run(args,text=True,capture_output=True,cwd=ROOT)
 if check and p.returncode: raise RuntimeError(f'{args[0]} failed: {p.stderr}')
 return p

def field(raw,name):
 m=re.search(r'(?:^|\s)'+re.escape(name)+r'=(\S+)',raw)
 return m.group(1) if m else None

def job(jobid):
 p=run(['scontrol','show','job',jobid,'-o'],False)
 if p.returncode==0:
  raw=p.stdout.strip()
  if jobid in JOBS:
   expected_name,expected_command=JOBS[jobid]
   if (field(raw,'JobName')!=expected_name or field(raw,'Command')!=expected_command
       or not (field(raw,'UserId') or '').endswith(f'({UID})')):
    raise RuntimeError('Job ownership or identity not verified: '+jobid)
  return {'id':jobid,'state':field(raw,'JobState'),'raw':raw}
 p=run(['sacct','-X','-n','-P','-j',jobid,'--format=JobIDRaw,State,ExitCode,UID'])
 rows=[x.split('|') for x in p.stdout.splitlines() if x.startswith(jobid+'|')]
 if len(rows)!=1 or rows[0][3]!=str(UID):
  raise RuntimeError('Cannot establish authoritative state/owner: '+jobid)
 return {'id':jobid,'state':rows[0][1].split()[0],'accounting':rows[0]}

def write(record):
 record['updated_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 temp=ACTIVATION.with_suffix('.tmp')
 temp.write_text(json.dumps(record,indent=2)+'\n'); temp.replace(ACTIVATION)

def cancel_pending(jobid,record):
 before=job(jobid)
 if before['state']=='PENDING':
  p=run(['scancel','--state=PENDING',jobid],False)
  record.setdefault('cancellations',[]).append({'job':jobid,'before':before,'exitcode':p.returncode,'stderr':p.stderr})
  write(record)
 return job(jobid)

def submit(record,key,stage,cpus,mem,args=(),dependency=None,array=None):
 if key in record.setdefault('cpu_jobs',{}):
  return record['cpu_jobs'][key]['job_id']
 cmd=['sbatch','--parsable','--partition=minor','--qos=minor_student_prio','--gres=none',
      '--job-name=fc-cpu-'+key,'--cpus-per-task='+str(cpus),'--mem='+mem,'--time=7-00:00:00',
      '--output='+str(FOLDER/('cpu-'+key+'-%A_%a.log'))]
 if dependency: cmd+=['--dependency=afterok:'+':'.join(dependency)]
 if array: cmd+=['--array='+array]
 cmd += [str(ROOT/'operations/cpu_fallback_stage.sh'),stage,*args]
 p=run(cmd)
 jobid=p.stdout.strip().split(';')[0]
 if not jobid.isdecimal(): raise RuntimeError('Invalid sbatch receipt: '+p.stdout)
 record['cpu_jobs'][key]={'job_id':jobid,'command':cmd,'submitted_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 write(record)
 return jobid

def main():
 if not os.environ.get('SLURM_JOB_ID'): raise SystemExit('Submit dispatcher using Slurm')
 os.environ['CUDA_VISIBLE_DEVICES']=''
 if os.getuid()!=UID: raise SystemExit('Wrong user')
 client_config=ROOT/'.cache/slurm-client/slurm.conf'
 if not client_config.is_file():
  raise RuntimeError('Private Slurm client config is missing')
 os.environ['SLURM_CONF']=str(client_config)
 record=json.loads(ACTIVATION.read_text()) if ACTIVATION.exists() else {'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'dispatcher_job':os.environ['SLURM_JOB_ID'],'cpu_jobs':{}}
 if record.get('complete'):
  print(json.dumps(record,indent=2),flush=True); return
 probe_path=ROOT/'artifacts/cluster/cpu-fallback-probe-1092071.json'
 probe=json.loads(probe_path.read_text())
 required={'judge','minicheck','alignscore','refchecker','similarity'}
 if probe.get('status')!='passed' or set(probe.get('stages',{}))!=required:
  raise RuntimeError('CPU model probe not passed; refusing untested production activation')
 record['cpu_probe']={'job_id':'1092071','report_sha256':hashlib.sha256(probe_path.read_bytes()).hexdigest()}
 states={j:job(j) for j in JOBS}
 record.setdefault('original_jobs_before',states); write(record)
 if states['1092027']['state'] in {'RUNNING','COMPLETED','COMPLETING'}:
  record.update(decision='GPU_JE_already_started',complete=True); write(record); return
 # Give an already running GPU test until the second deadline check to finish.
 now=datetime.datetime.now(ZoneInfo('Europe/Berlin'))
 cutoff=now.replace(hour=2,minute=40,second=0,microsecond=0)
 if states['1092067']['state']=='RUNNING' and now<cutoff:
  record.update(decision='GPU_test_running_retry_at_0240',complete=False)
  write(record); print(json.dumps(record,indent=2),flush=True); return
 # A pending-only filter prevents cancelling a verifier that just acquired a GPU.
 production=cancel_pending('1092025',record)
 hybrid=production['state'] in {'RUNNING','COMPLETED','COMPLETING'}
 if production['state']=='PENDING': raise RuntimeError('GPU producer still pending after attempted cancellation')
 judge=cancel_pending('1092027',record)
 if judge['state'] in {'RUNNING','COMPLETED','COMPLETING'}:
  record.update(decision='GPU_JE_started_during_check',complete=True); write(record); return
 for jid in ['1092068','1092067']:
  cancel_pending(jid,record)
 config=ROOT/('operations/judge_only_cpu_fallback.yaml' if hybrid else 'operations/cpu_fallback.yaml')
 p=run([str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'operations/cpu_fallback.py'),'init','--config',str(config)])
 record['initialization_stdout']=p.stdout
 receipt=json.loads((FOLDER/'cpu_fallback_run.json').read_text())
 record.update(decision='GPU_verifiers_CPU_JE' if hybrid else 'CPU_verifiers_and_JE',cpu_run=receipt['pilot_run'],config=str(config))
 write(record)
 parts=ROOT/'runs/20261129T225038538861Z_vitaminc_1000_cluster_1024_pilot_3531ab9b/signal_parts'
 dependencies=[]
 if not all((parts/f'qafacteval.8.{i}.manifest.json').is_file() for i in range(8)):
  dependencies.append('1092055')
 if hybrid:
  if production['state']!='COMPLETED':
   dependencies.append('1092025')
 else:
  dependencies.append(submit(record,'minicheck','score',2,'10G',['--name','minicheck']))
  dependencies.append(submit(record,'alignscore','score',2,'10G',['--name','alignscore']))
  dependencies.append(submit(record,'similarity','score',2,'4G',['--name','similarity']))
  # Two independent 500-example shards; each uses its own SQLite cache.
  dependencies.append(submit(record,'refchecker','score',8,'48G',['--name','refchecker','--num-shards','2'],array='0-1%2'))
 args=['--import-all'] if hybrid else []
 submit(record,'JE','judge',8,'32G',args,dependency=dependencies)
 record.update(complete=True,original_jobs_after={j:job(j) for j in JOBS})
 write(record)
 print(json.dumps(record,indent=2),flush=True)

if __name__=='__main__':
 main()
