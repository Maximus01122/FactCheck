"""Safety scenarios for the one-shot dispatcher; all Slurm calls are simulated."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest

SOURCE=Path(__file__).with_name('deadline_cpu_switch.py')

class DispatcherScenarios(unittest.TestCase):
    def scenario(self, production='PENDING', judge='PENDING', probe='PENDING', race=False):
        spec=importlib.util.spec_from_file_location('deadline_fixture',SOURCE)
        d=importlib.util.module_from_spec(spec); spec.loader.exec_module(d)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            d.ROOT=root; d.FOLDER=root/'launch'; d.FOLDER.mkdir()
            d.ACTIVATION=d.FOLDER/'activation.json'
            client=root/'.cache/slurm-client/slurm.conf'
            client.parent.mkdir(parents=True)
            client.write_text('ClusterName=fixture-only-no-real-commands\n')
            path=root/'artifacts/cluster/cpu-fallback-probe-1092071.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({'status':'passed','stages':{n:{} for n in ['judge','minicheck','alignscore','refchecker','similarity']}}))
            d.os=types.SimpleNamespace(environ={'SLURM_JOB_ID':'999'},getuid=lambda:33284)
            states={'1092025':production,'1092027':judge,'1092067':probe,'1092068':'PENDING'}
            calls=[]; submissions=[]
            def mock(args,check=True):
                calls.append(args)
                if args[0]=='scontrol':
                    jid=args[3]; name,command=d.JOBS[jid]
                    text=f'JobId={jid} JobName={name} UserId=fuchs(33284) JobState={states[jid]} Command={command}'
                elif args[0]=='scancel':
                    self.assertEqual(args[1],'--state=PENDING')
                    jid=args[2]; self.assertIn(jid,d.JOBS)
                    if states[jid]=='PENDING':
                        states[jid]='RUNNING' if race and jid=='1092025' else 'CANCELLED'
                    text=''
                elif args[0]=='sbatch':
                    submissions.append(args)
                    text=str(2000000+len(submissions))
                elif args[0].endswith('/.venv/bin/python'):
                    (d.FOLDER/'cpu_fallback_run.json').write_text(json.dumps({'pilot_run':str(root/'cpu_run')}))
                    text='{}'
                else:
                    raise AssertionError(args)
                return types.SimpleNamespace(returncode=0,stdout=text,stderr='')
            d.run=mock
            d.main()
            record=json.loads(d.ACTIVATION.read_text())
            self.assertTrue(all(c[2] in d.JOBS for c in calls if c[0]=='scancel'))
            return record,states,submissions,calls

    def test_full_cpu_pipeline_and_pending_only_cancellation(self):
        record,states,submissions,calls=self.scenario()
        self.assertEqual(record['decision'],'CPU_verifiers_and_JE')
        self.assertEqual(set(record['cpu_jobs']),{'minicheck','alignscore','similarity','refchecker','JE'})
        self.assertEqual(set(states.values()),{'CANCELLED'})
        ref=next(c for c in submissions if '--job-name=fc-cpu-refchecker' in c)
        self.assertIn('--array=0-1%2',ref)
        for c in submissions:
            self.assertIn('--partition=minor',c); self.assertIn('--qos=minor_student_prio',c); self.assertIn('--gres=none',c)
        je=submissions[-1]
        deps=next(v for v in je if v.startswith('--dependency=afterok:')).split(':')[1:]
        self.assertEqual(set(deps),{'1092055','2000001','2000002','2000003','2000004'})

    def test_running_gpu_producer_is_preserved(self):
        record,states,submissions,calls=self.scenario(production='RUNNING')
        self.assertEqual(record['decision'],'GPU_verifiers_CPU_JE')
        self.assertEqual(states['1092025'],'RUNNING')
        self.assertEqual(set(record['cpu_jobs']),{'JE'})
        self.assertIn('--dependency=afterok:1092055:1092025',submissions[0])
        self.assertIn('--import-all',submissions[0])

    def test_gpu_judge_already_running_prevents_duplicate_pipeline(self):
        record,states,submissions,calls=self.scenario(production='COMPLETED',judge='RUNNING')
        self.assertEqual(record['decision'],'GPU_JE_already_started')
        self.assertFalse(submissions)
        self.assertFalse([c for c in calls if c[0]=='scancel'])

    def test_pending_to_running_race_keeps_gpu_verifier(self):
        record,states,submissions,calls=self.scenario(race=True)
        self.assertEqual(record['decision'],'GPU_verifiers_CPU_JE')
        self.assertEqual(states['1092025'],'RUNNING')
        self.assertEqual(len(submissions),1)

if __name__=='__main__':
    unittest.main()
