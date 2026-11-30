"""Resume only missing RefChecker inputs on GPU, retaining actual per-row producers."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from gpu_continuation_data import (canonical, combine_refchecker, completed_signals, digest,
    input_hash, read_jsonl, sha, snapshot_cpu, write_json, write_jsonl)

ROOT=Path('/nfs/data8/fuchs/FactCheck')
LAUNCH=ROOT/'artifacts/pilot_launch/20261129T223512Z'
SOURCES={'1092089_0':'fc-cpu-refchecker','1092089_1':'fc-cpu-refchecker','1092090':'fc-cpu-JE'}


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def command(args, check=True):
    p=subprocess.run(args,cwd=ROOT,text=True,capture_output=True,timeout=120)
    if check and p.returncode:
        raise RuntimeError(f'{args[0]} failed: {p.stderr}')
    return p


def field(raw,name):
    m=re.search(r'(?:^|\s)'+re.escape(name)+r'=(\S+)',raw)
    return m.group(1) if m else None


def owned_job(jid):
    if jid not in SOURCES:
        raise ValueError('Job is not an explicitly known source job')
    p=command(['scontrol','show','job',jid,'-o'],False)
    if p.returncode:
        # A completed old producer may already have left scontrol; no mutation allowed.
        q=command(['sacct','-X','-n','-P','-j',jid,'--format=JobID,State,UID'])
        rows=[s.split('|') for s in q.stdout.splitlines() if s.startswith(jid+'|')]
        if len(rows)==1 and rows[0][2]=='33284' and rows[0][1]=='COMPLETED':
            return {'JobState':'COMPLETED','raw':q.stdout}
        raise RuntimeError('Cannot establish live ownership of '+jid)
    raw=p.stdout.strip()
    if (not (field(raw,'UserId') or '').endswith('(33284)') or field(raw,'JobName')!=SOURCES[jid]
            or field(raw,'Command')!=str(ROOT/'operations/cpu_fallback_stage.sh')):
        raise RuntimeError('Source job owner/name/command changed: '+jid)
    return {'JobState':field(raw,'JobState'),'raw':raw}


def save_state(work,state):
    state['updated_at_utc']=timestamp()
    write_json(work/'state.json',state)


def pause_source(jid,work,state):
    job=owned_job(jid)
    if job['JobState']=='COMPLETED':
        return
    state.setdefault('held_cpu_tasks',[])
    if jid not in state['held_cpu_tasks']:
        state['held_cpu_tasks'].append(jid)
    save_state(work,state)
    if job['JobState']=='RUNNING':
        result=command(['scontrol','requeuehold',jid])
    elif job['JobState']=='PENDING':
        result=command(['scontrol','hold',jid])
    else:
        raise RuntimeError('Unexpected source job state: '+str(job))
    state.setdefault('job_mutations',[]).append({'time':timestamp(),'job':jid,'action':'hold','before':job,'stdout':result.stdout})
    save_state(work,state)
    for _ in range(45):
        current=owned_job(jid)
        if current['JobState']=='PENDING':
            return
        time.sleep(1)
    raise RuntimeError('Source producer has not reached a quiescent held state')


def recover(work):
    state=json.loads((work/'state.json').read_text())
    if state.get('features_ready'):
        print('Frozen complete features retained; GPU JE can resume from its recorded child run.',flush=True)
        return
    # The old JE is cancelled only after the replacement feature snapshot is complete.
    if owned_job('1092090')['JobState']!='PENDING':
        return
    recovered=[]
    for jid in state.get('held_cpu_tasks',[]):
        job=owned_job(jid)
        if job['JobState']=='PENDING' and field(job['raw'],'Priority')=='0':
            command(['scontrol','release',jid])
            recovered.append(jid)
    state['recovered_cpu_tasks']=recovered
    save_state(work,state)
    print(json.dumps({'restored_own_CPU_tasks':recovered}),flush=True)


def prepare(work):
    receipt=json.loads((LAUNCH/'cpu_fallback_run.json').read_text())
    init={'created_at_utc':timestamp(),'cpu_run':receipt['pilot_run'],
          'original_run':receipt['original_pilot'],'original_j0':receipt['original_j0'],
          'protected_baseline_files':receipt['baseline_files'],
          'cpu_platforms':{'0':'Linux-6.8.0-149-generic-x86_64-with-glibc2.39',
                           '1':'Linux-6.8.0-147-generic-x86_64-with-glibc2.39'},
          'compute_config':str(ROOT/'operations/gpu_continuation.yaml'),
          'policy':'Keep every completed CPU signal unchanged; GPU scores only missing inputs; record original per-row producer.',
          'source_jobs':SOURCES}
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/'init.json',init)
    save_state(work,{'phase':'prepared','held_cpu_tasks':[]})
    snapshot=snapshot_cpu(ROOT,work,'initial')
    examples=read_jsonl(ROOT/'artifacts/data/pilot_evaluation.jsonl')
    signals,identities,ledger=completed_signals(ROOT,Path(init['cpu_run']),Path(init['original_run']),examples)
    if any(len(v)!=5 for v in signals.values()):
        raise ValueError('Missing completed non-RefChecker signals')
    write_json(work/'prepare_report.json',{'status':'passed','retained_CPU_examples':snapshot['count'],
        'all_1000_other_five_signal_sets_validated':True,'producer_identities_verified':True})
    print(json.dumps({'work':str(work),'CPU_examples':snapshot['count'],'status':'prepared'}),flush=True)


def memory():
    import resource
    result={'process_max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cgroups':{}}
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        parts=line.split(':',2)
        if parts[0]!='0': continue
        p=Path('/sys/fs/cgroup')/parts[2].lstrip('/')
        for parent in (p,*p.parents):
            if str(parent)=='/sys/fs':break
            if (parent/'memory.peak').exists():
                result['cgroups'][str(parent)]={n:(parent/n).read_text().strip() for n in ('memory.current','memory.peak','memory.max') if (parent/n).exists()}
    import torch
    if torch.cuda.is_available():
        result['GPU_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    return result


def run_gpu(work):
    import torch
    from factcheck.config import load_config
    from factcheck.data import load_examples
    from factcheck.models import HFJudge
    from factcheck.resources import resolve_models,resolved_spec
    from factcheck.runtime import create_run,environment
    from factcheck.schema import Signal
    from factcheck.verifiers.base import score_examples,signal_identity
    from factcheck.prompts import prompt_messages,strict_json
    from factcheck.evaluation import evaluate
    from factcheck.metrics import paired_compare,report
    from factcheck.conflicts import write_conflict_analysis

    init=json.loads((work/'init.json').read_text())
    state=json.loads((work/'state.json').read_text())
    for p,expected in init['protected_baseline_files'].items():
        if sha(p)!=expected:raise ValueError('Original baseline changed')
    gpu=load_config(init['compute_config'])
    gpu.cache_path=str(work/'gpu_refchecker.sqlite')
    examples=load_examples(gpu,'pilot_evaluation')
    raw=read_jsonl(ROOT/'artifacts/data/pilot_evaluation.jsonl')
    if len(examples)!=1000:raise ValueError('Pilot must still contain 1000 inputs')
    lock=resolve_models(gpu)
    if not torch.cuda.is_available():raise RuntimeError('Allocated GPU is not usable')
    assert torch.cuda.get_device_properties(0).total_memory>=22*1024**3
    x=torch.ones((16,16),device='cuda',dtype=torch.bfloat16)
    assert torch.isfinite(x@x).all()
    del x
    compute=create_run(gpu,'gpu_continuation',{'source_cpu_run':init['cpu_run'],
        'initial_cpu_snapshot':sha(work/'initial-cpu-snapshot.json'),
        'data':sha(ROOT/'artifacts/data/pilot_evaluation.jsonl')},lock,state.get('compute_run'))
    state.update(compute_run=str(compute),gpu_job=os.environ['SLURM_JOB_ID'])
    save_state(work,state)
    snapshots=compute/'continuation_sources';snapshots.mkdir(exist_ok=True)
    for name in ('gpu_continuation.py','gpu_continuation_data.py','gpu_continuation.sh','gpu_continuation.yaml'):
        p=ROOT/'operations'/name
        target=snapshots/name
        if target.exists() and sha(target)!=sha(p):raise ValueError('GPU orchestration changed during continuation')
        if not target.exists():shutil.copy2(p,target)
    if not state.get('features_ready'):
        initial=read_jsonl(work/'initial-cpu-rows.jsonl')
        completed={r['example_id']:r for r in initial}
        by_id={e.id:e for e in examples}
        sample=[by_id[initial[0]['example_id']]]
        candidates=[e for e in examples if e.id not in completed]
        if candidates:
            sample.append(max(candidates,key=lambda e:len(e.claim)+sum(len(x.text) for x in e.evidence)))
        elif len(initial)>1:
            sample.append(by_id[initial[1]['example_id']])
        print('GPU_SMOKE_REF_START',len(sample),flush=True)
        scores,identities=score_examples(gpu,sample,lock,['refchecker'])
        if any(scores[e.id]['refchecker'].status=='error' for e in sample):raise RuntimeError('GPU RefChecker smoke failed')
        other,_,_=completed_signals(ROOT,Path(init['cpu_run']),Path(init['original_run']),raw)
        supplied={n:Signal.model_validate(v) for n,v in other[sample[0].id].items()}
        supplied['refchecker']=scores[sample[0].id]['refchecker']
        print('GPU_SMOKE_JUDGE_START',flush=True)
        judge=HFJudge(resolved_spec(gpu,lock,'judge'))
        try:
            output=judge.generate(prompt_messages(gpu.path(gpu.prompt).read_text(),sample[0],supplied,gpu.prompt_signal_scales,gpu.prompt_score_normalization))
        finally:judge.close()
        try:strict_json(output['text']); json_valid=True
        except Exception:json_valid=False
        probe={'status':'passed','environment':environment(),'memory':memory(),'judge_output':output,
               'judge_json_valid':json_valid,'sample_ids':[e.id for e in sample],
               'refchecker_identity':identities['refchecker'],
               'CPU_GPU_overlap_comparison':[{'id':e.id,'cpu_score':completed[e.id]['signal']['score'],'gpu_score':scores[e.id]['refchecker'].score} for e in sample if e.id in completed]}
        write_json(work/'gpu_smoke.json',probe)
        state['phase']='GPU_smoke_passed';save_state(work,state)
        print('GPU_SMOKE_PASSED',json.dumps(probe['memory']),flush=True)
        # The other CPU producer is stopped only after successful actual GPU model tests.
        pause_source('1092089_0',work,state)
        frozen=snapshot_cpu(ROOT,work,'final')
        cpu_rows=read_jsonl(frozen['rows'])
        done={r['example_id'] for r in cpu_rows}
        remaining=[e for e in examples if e.id not in done]
        print('GPU_REMAINDER',len(remaining),'CPU_PRESERVED',len(done),flush=True)
        state.update(phase='GPU_refchecker',retained_CPU_examples=len(done),GPU_remaining=len(remaining))
        save_state(work,state)
        if remaining:
            scored,identity=score_examples(gpu,remaining,lock,['refchecker'])
            gpu_values={e.id:scored[e.id]['refchecker'].model_dump(mode='json') for e in remaining}
            gpu_identity=identity['refchecker']
        else:
            gpu_values={};gpu_identity=identities['refchecker']
        ref,assignment=combine_refchecker(raw,cpu_rows,gpu_values,digest(gpu_identity))
        signals,canon,other_ledger=completed_signals(ROOT,Path(init['cpu_run']),Path(init['original_run']),raw)
        for e in raw:signals[e['id']]['refchecker']=ref[e['id']]
        producers=dict(frozen['producers'])
        producers[digest(gpu_identity)]={'identity':gpu_identity,'device':'cuda','source_run':str(compute),'used_examples':len(gpu_values)}
        ledger={'policy':init['policy'],'refchecker_producers':producers,'refchecker_assignment':assignment,
                'other_signal_producers':other_ledger,'CPU_preserved_count':len(cpu_rows),'GPU_count':len(gpu_values),
                'source_snapshot':frozen,'original_baseline':init['original_j0']}
        ledger_path=compute/'producer_ledger.json';write_json(ledger_path,ledger)
        raw_eval=gpu.model_dump(mode='json')
        raw_eval.update(name=gpu.name+'_JE_frozen_mixed_producers',loaded_configs={})
        raw_eval['verifiers']['refchecker']={'backend':'frozen_refchecker_outputs','enabled':True,'models':{},
            'options':{'method':'Original RefChecker; immutable replay of explicitly recorded CPU/GPU producers',
                       'producer_ledger':str(ledger_path),'producer_ledger_sha256':sha(ledger_path)}}
        eval_path=compute/'JE_config.json';write_json(eval_path,raw_eval)
        evaluation=load_config(eval_path);eval_lock=resolve_models(evaluation)
        canon['refchecker']=signal_identity(evaluation,eval_lock,'refchecker',
            {'kind':'frozen_mixed_CPU_GPU_outputs','producer_ledger_sha256':sha(ledger_path)})
        features=compute/'features_snapshot/pilot_evaluation.jsonl'
        rows=[{'example_id':e['id'],'input_hash':input_hash(e),'signals':signals[e['id']]} for e in raw]
        write_jsonl(features,rows)
        write_json(features.with_suffix('.manifest.json'),{'sha256':sha(features),'identities':canon,
            'example_ids':[e.id for e in examples],'producer_ledger_sha256':sha(ledger_path)})
        # Exercise the unchanged strict loader before replacing the old pending judge.
        from factcheck.verifiers.base import load_features
        load_features(evaluation,'pilot_evaluation',examples,eval_lock,evaluation.conditions['JE'],features)
        state.update(features_ready=True,features=str(features),features_sha256=sha(features),eval_config=str(eval_path),phase='features_ready')
        save_state(work,state)
        # Preserve every old cache/file; cancel only known own pending/held jobs.
        for jid in ('1092090','1092089_0','1092089_1'):
            job=owned_job(jid)
            if job['JobState']=='PENDING':
                p=command(['scancel','--state=PENDING',jid])
                state.setdefault('job_mutations',[]).append({'time':timestamp(),'job':jid,'action':'cancel_pending','before':job,'stdout':p.stdout})
            elif jid=='1092090' and job['JobState']=='RUNNING':
                raise RuntimeError('Old CPU JE started unexpectedly; preserving it instead of overwriting predictions')
        save_state(work,state)
    evaluation=load_config(state['eval_config'])
    eval_lock=resolve_models(evaluation)
    features=Path(state['features'])
    if sha(features)!=state['features_sha256']:raise ValueError('Frozen mixed features changed')
    from factcheck.verifiers.base import load_features
    signals,_=load_features(evaluation,'pilot_evaluation',examples,eval_lock,evaluation.conditions['JE'],features)
    write_conflict_analysis(evaluation,examples,signals,evaluation.conditions['JE'],compute/'conflict_analysis',
        provenance={'feature_sha256':state['features_sha256'],'producer_ledger':str(compute/'producer_ledger.json')})
    state['phase']='GPU_JE';save_state(work,state)
    def remember(path):
        state['judge_with_signals_run']=str(path);save_state(work,state)
    right=evaluate(evaluation,'pilot_evaluation',['JE'],state.get('judge_with_signals_run'),on_run_created=remember,features_path=features)
    left=read_jsonl(Path(init['original_j0'])/'predictions.jsonl')
    predicted=read_jsonl(right/'predictions.jsonl')
    write_jsonl(compute/'predictions.jsonl',left+predicted)
    write_json(compute/'metrics.json',report(left+predicted))
    comparison=paired_compare(left,predicted,evaluation.bootstrap_samples,evaluation.seed)
    comparison.update(baseline_run=init['original_j0'],ensemble_run=str(right),
        producer_ledger_sha256=sha(compute/'producer_ledger.json'),
        execution_policy='Original GPU J0; GPU JE; CPU RefChecker outputs retained and remaining RefChecker outputs computed on GPU.')
    write_json(compute/'comparison.json',comparison)
    write_conflict_analysis(evaluation,examples,signals,evaluation.conditions['JE'],compute/'conflict_analysis',left,predicted,
        provenance={'feature_sha256':state['features_sha256'],'producer_ledger':str(compute/'producer_ledger.json')})
    for p,expected in init['protected_baseline_files'].items():
        if sha(p)!=expected:raise ValueError('Protected baseline changed')
    state.update(phase='complete',complete=True);save_state(work,state)
    print('GPU_CONTINUATION_COMPLETE',str(compute),flush=True)


def activate(work):
    if json.loads((work/'prepare_report.json').read_text())['status']!='passed':
        raise RuntimeError('CPU snapshot preparation not passed')
    if json.loads((ROOT/'artifacts/cluster/gpu_continuation_validation.json').read_text())['status']!='passed':
        raise RuntimeError('Transport/strict feature-loader validation not passed')
    state=json.loads((work/'state.json').read_text())
    if state.get('gpu_job'):
        raise RuntimeError('An allocation is already registered; inspect it instead of duplicating it')
    inventory=json.loads(command(['scontrol','show','nodes','--json']).stdout)
    allowed={'nvidia_rtx_a6000':0,'nvidia_a100-pcie-40gb':1,'nvidia_a40':2,'nvidia_l40s':3,'geforce_rtx_3090':4}
    choices=[]
    for node in inventory['nodes']:
        if 'major' not in node['partitions'] or any(x in node['state'] for x in ('DOWN','NOT_RESPONDING')):continue
        match=re.search(r'gpu:([^:(),]+):(\d+)',node['gres'])
        used=re.search(r'gpu:[^:(),]+:(\d+)',node['gres_used'])
        if not match or match[1] not in allowed:continue
        free=int(match[2])-(int(used[1]) if used else 0)
        memory_mib=node['real_memory']-node['alloc_memory']
        if free>0 and memory_mib>=7*1024 and node['cpus']-node['alloc_cpus']>=4:
            choices.append((allowed[match[1]],node['name'],match[1],min(24,int(memory_mib//1024))))
    if not choices:raise RuntimeError('No suitable free GPU plus at least 7 GiB host RAM')
    _,node,gpu_type,ram_gib=min(choices,key=lambda x:(x[3]<24,x[0],-x[3],x[1]))
    write_json(work/'capacity_at_activation.json',{'time':timestamp(),'inventory':inventory,'chosen':{'node':node,'GPU_type':gpu_type,'host_RAM_GiB':ram_gib}})
    args=['sbatch','--parsable','--hold','--partition=major','--qos=major_student','--nodelist='+node,
        '--gres=gpu:'+gpu_type+':1','--cpus-per-task=4','--mem='+str(ram_gib)+'G','--time=04:00:00',
        '--open-mode=append','--job-name=fc-gpu-ref-JE','--output='+str(work/'GPU-%j.log'),
        'operations/gpu_continuation.sh','run','--work',str(work)]
    allocation=command(args).stdout.strip().split(';')[0]
    if not allocation.isdecimal():raise RuntimeError('Invalid GPU allocation receipt')
    state.update(gpu_job=allocation,phase='GPU_queued_held',chosen_node=node,host_RAM_GiB=ram_gib)
    save_state(work,state)
    safety=command(['sbatch','--parsable','--partition=minor','--qos=minor_student_prio','--gres=none',
        '--cpus-per-task=1','--mem=1G','--time=00:05:00','--dependency=afterany:'+allocation,
        '--job-name=fc-gpu-resume-safety','--output='+str(work/'safety-%j.log'),
        'operations/gpu_continuation.sh','recover','--work',str(work)]).stdout.strip().split(';')[0]
    state['safety_job']=safety;save_state(work,state)
    # Free the single-major-job quota only after both the held GPU job and recovery exist.
    pause_source('1092089_1',work,state)
    gpu_job=command(['scontrol','show','job',allocation,'-o']).stdout
    if (field(gpu_job,'JobName')!='fc-gpu-ref-JE' or not (field(gpu_job,'UserId') or '').endswith('(33284)')
            or field(gpu_job,'Command')!=str(ROOT/'operations/gpu_continuation.sh')):
        raise RuntimeError('GPU job ownership changed')
    command(['scontrol','release',allocation])
    state['phase']='GPU_allocation_released';save_state(work,state)
    print(json.dumps({'GPU_job':allocation,'node':node,'RAM_GiB':ram_gib,'safety_job':safety,'CPU_part_1_held_for_major_quota':True}),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','activate','run','recover'])
    parser.add_argument('--work',required=True)
    args=parser.parse_args();work=Path(args.work)
    if not os.environ.get('SLURM_JOB_ID'):raise SystemExit('Use Slurm; never run model workloads on the login node')
    os.environ['SLURM_CONF']=str(ROOT/'.cache/slurm-client/slurm.conf')
    if args.stage=='prepare':prepare(work)
    elif args.stage=='activate':activate(work)
    elif args.stage=='recover':recover(work)
    else:
        try:run_gpu(work)
        except BaseException as exc:
            if (work/'state.json').exists():
                state=json.loads((work/'state.json').read_text());state.update(error=repr(exc),failed_at_utc=timestamp());save_state(work,state)
            try:recover(work)
            except Exception as recovery_error:print('CPU_RECOVERY_ERROR',repr(recovery_error),flush=True)
            raise

if __name__=='__main__':main()
