#!/usr/bin/env python3
"""One-shot Slurm resource assessment. Never runs model computations."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path('/nfs/data8/fuchs/FactCheck')
PRODUCTION = '1092025'
NAMES = ['minicheck', 'alignscore', 'refchecker', 'similarity']
# Only these inventoried nodes are eligible for the unchanged BF16 model stack.
GPU_BY_NODE = {
    'worker-3': ('geforce_rtx_3090', 'RTX 3090'),
    'worker-4': ('nvidia_a100-pcie-40gb', 'A100'),
    'worker-5': ('nvidia_rtx_a6000', 'RTX A6000'),
    'worker-6': ('nvidia_rtx_a6000', 'RTX A6000'),
    'worker-7': ('nvidia_a40', 'A40'),
    'worker-9': ('nvidia_l40s', 'L40S'),
}

def tested_target(probe_job, report):
    node = field(probe_job, 'NodeList')
    expected = GPU_BY_NODE.get(node)
    devices = report.get('environment', {}).get('torch', {}).get('devices', [])
    if expected and len(devices) == 1 and expected[1].lower() in devices[0].lower():
        return node, expected[0]
    return None


def command(*args):
    return subprocess.check_output(args, text=True).strip()

def field(text, name):
    m = re.search(r'(?:^|\s)' + re.escape(name) + r'=(\S+)', text)
    return m.group(1) if m else None

def assess(probe, report, probe_job, production):
    checks = {
        'probe_completed_successfully': field(probe_job, 'JobState') == 'COMPLETED' and field(probe_job, 'ExitCode') == '0:0',
        'report_matches_probe': report.get('job_id') == probe,
        'all_stages_passed': report.get('status') == 'passed' and report.get('names') == NAMES and report.get('examples') == 10 and all(len(report.get('stages', {}).get(n, {}).get('scores', [])) == 10 for n in NAMES),
        'tested_limit_10_GiB': report.get('allocation_ram_mib') == 10240,
        'tested_GPU_and_node_supported': tested_target(probe_job, report) is not None,
        'same_BF16_precision': bool(report.get('effective_dtypes')) and all(v == 'torch.bfloat16' for v in report.get('effective_dtypes', {}).values()),
        'production_still_pending': field(production, 'JobState') == 'PENDING',
        'production_still_24G': field(production, 'MinMemoryNode') == '24G',
        'production_GPU_unchanged': field(production, 'TresPerNode') == 'gres/gpu:nvidia_rtx_a6000:1',
        'production_CPU_unchanged': field(production, 'NumCPUs') == '4',
        'production_command_unchanged': field(production, 'Command') == str(ROOT / 'scripts/cluster_pilot_stage.sh'),
    }
    # A scoped cgroup peak includes children (notably AlignScore); global node peaks do not.
    scoped = {}
    for path, data in report.get('memory', {}).get('cgroup', {}).items():
        if re.search(r'job[_-]' + re.escape(probe) + r'(?:/|\.|$)', path):
            maximum, peak = data.get('memory.max'), data.get('memory.peak')
            if str(maximum).isdigit() and str(peak).isdigit() and int(maximum) <= 10 * 1024**3:
                scoped[path] = int(peak)
    checks['job_scoped_peak_measured_under_test_limit'] = bool(scoped) and all(0 < p <= 10 * 1024**3 for p in scoped.values())
    return checks, scoped

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    assert args.probe.isdecimal()
    report_path = ROOT / f'artifacts/cluster/gpu-verifier-memory-{args.probe}.json'
    before = command('scontrol', 'show', 'job', PRODUCTION, '-o')
    probe_job = command('scontrol', 'show', 'job', args.probe, '-o')
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    checks, peaks = assess(args.probe, report, probe_job, before)
    receipt = {
        'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'probe': args.probe, 'production_job': PRODUCTION, 'checks': checks,
        'job_scoped_peaks_bytes': peaks, 'probe_job': probe_job, 'before': before,
        'test_report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest() if report_path.exists() else None,
        'assessor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'decision': 'unchanged',
        'tested_target': tested_target(probe_job, report),
        'rationale': 'Only a successful ten-example, four-verifier BF16 run at 10 GiB with a scoped peak permits 14 GiB production RAM on that tested node and GPU type (4 GiB headroom). Models, config and environments stay fixed; this is not a full-1000 memory guarantee.',
    }
    if all(checks.values()) and args.apply:
        node, gpu_type = tested_target(probe_job, report)
        # Pin to the node that actually passed; other nodes' drivers were not tested.
        update = subprocess.run(['scontrol', 'update', 'JobId=' + PRODUCTION,
                                 'MinMemoryNode=14336', 'Gres=gpu:' + gpu_type + ':1',
                                 'ReqNodeList=' + node], text=True, capture_output=True)
        receipt.update(update_exitcode=update.returncode, update_stdout=update.stdout, update_stderr=update.stderr)
        after = command('scontrol', 'show', 'job', PRODUCTION, '-o')
        receipt['after'] = after
        confirmed = (update.returncode == 0 and field(after, 'MinMemoryNode') == '14G'
                     and field(after, 'TresPerNode') == 'gres/gpu:' + gpu_type + ':1'
                     and field(after, 'ReqNodeList') == node)
        receipt['decision'] = 'reduced_to_14_GiB_on_tested_GPU' if confirmed else 'update_not_confirmed'
    target = ROOT / f'artifacts/pilot_launch/20261129T223512Z/gpu_memory_assessment_{args.probe}.json'
    target.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)

if __name__ == '__main__':
    main()
