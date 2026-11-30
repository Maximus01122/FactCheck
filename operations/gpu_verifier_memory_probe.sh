#!/usr/bin/env bash
#
#SBATCH --job-name torch-test
#SBATCH --output=res.txt
#SBATCH --ntasks=1
#SBATCH --time=10:00
#SBATCH --gres=gpu:1
#SBATCH --partition=major
#SBATCH --qos=major_student
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || exit 2
cd /nfs/data8/fuchs/FactCheck
source scripts/cluster_env.sh
source scripts/stage_imports.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
date -u
hostname
timeout --kill-after=5s 20s nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv/bin/python -u - <<'PY'
import json, os, resource, time
from pathlib import Path
import torch
from factcheck.config import load_config
from factcheck.io import file_hash, read_jsonl, write_json
from factcheck.models import torch_options
from factcheck.resources import resolve_models
from factcheck.runtime import environment
from factcheck.schema import Example
from factcheck.verifiers.base import score_examples

job=os.environ['SLURM_JOB_ID']
target=Path(f'artifacts/cluster/gpu-verifier-memory-{job}.json')
config=load_config('configs/cluster_pilot_1024.yaml')
config.cache_path=f'artifacts/cluster/gpu-verifier-memory-{job}.sqlite'
examples=[Example.model_validate(r) for r in read_jsonl(Path('artifacts/readiness/examples.jsonl'))]
names=['minicheck','alignscore','refchecker','similarity']
cg=[]
for line in Path('/proc/self/cgroup').read_text().splitlines():
    parts=line.split(':',2)
    if parts[0]=='0':
        path=Path('/sys/fs/cgroup')/parts[2].lstrip('/')
        for p in (path,*path.parents):
            if str(p)=='/sys/fs': break
            if (p/'memory.peak').is_file(): cg.append(p)

def memory():
    value={'process_max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'child_process_max_rss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}
    value['cgroup']={str(p):{n:(p/n).read_text().strip() for n in ('memory.current','memory.peak','memory.max') if (p/n).is_file()} for p in cg}
    if torch.cuda.is_available(): value['gpu_max_allocated_bytes']=torch.cuda.max_memory_allocated()
    return value

report={'purpose':'Separate GPU verifier memory probe on the ten existing development examples; no pilot signals overwritten', 'job_id':job,'names':names,'examples':len(examples),'allocation_ram_mib':int(os.environ.get('SLURM_MEM_PER_NODE','0')),'environment':environment(),'source_example_sha256':file_hash(Path('artifacts/readiness/examples.jsonl')),'stages':{},'status':'initializing'}
write_json(target,report)
try:
    assert torch.cuda.is_available(), 'No usable GPU'
    print('CUDA architectures:',torch.cuda.get_arch_list(),flush=True)
    print('Device capability:',torch.cuda.get_device_capability(),flush=True)
    dtypes={f'{n}.{role}':str(torch_options(spec)[1]) for n in ('minicheck','refchecker','similarity') for role,spec in config.verifiers[n].models.items()}
    report['effective_dtypes']=dtypes
    assert all(v=='torch.bfloat16' for v in dtypes.values()), 'Probe must preserve the A6000 auto dtype: BF16'
    x=torch.ones((16,16),device='cuda',dtype=torch.bfloat16)
    assert torch.isfinite(x@x).all(), 'BF16 CUDA operation failed'
    print('GPU and BF16 operation passed',flush=True)
    lock=resolve_models(config)
    for name in names:
        print('START',name,flush=True)
        start=time.monotonic()
        signals,identities=score_examples(config,examples,lock,[name])
        assert all(signals[e.id][name].status=='ok' for e in examples), name+' did not return ten valid signals'
        report['stages'][name]={'elapsed_seconds':time.monotonic()-start,'scores':[signals[e.id][name].score for e in examples],'identity':identities[name],'memory':memory()}
        print('DONE',name,json.dumps(report['stages'][name]['memory']),flush=True)
        write_json(target,report)
    report['status']='passed'
except BaseException as exc:
    report.update(status='failed',error=repr(exc))
    raise
finally:
    report['memory']=memory()
    write_json(target,report)
    print('PROBE',report['status'],json.dumps(report['memory']),flush=True)
PY
date -u
