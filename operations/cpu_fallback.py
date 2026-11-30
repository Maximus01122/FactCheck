"""Explicit CPU continuation of the frozen pilot, with original producer receipts."""
from __future__ import annotations
import argparse
import json
import os
import shutil
from pathlib import Path
from factcheck.config import load_config
from factcheck.io import digest, file_hash, read_jsonl, write_json
from factcheck.models import adapter_identity
from factcheck.pilot import run_pilot
from factcheck.pilot_parts import pilot_inputs, score_pilot_parts
from factcheck.resources import resolve_models
from factcheck.runtime import create_run
from factcheck.verifiers.base import compatible_identity, signal_identity
from factcheck.verifiers.units import sentences

ROOT = Path('/nfs/data8/fuchs/FactCheck')
ORIGINAL = ROOT / 'runs/20261129T225038538861Z_vitaminc_1000_cluster_1024_pilot_3531ab9b'
RECEIPT = ROOT / 'artifacts/pilot_launch/20261129T223512Z/cpu_fallback_run.json'


def compatible_method(original, cpu):
    """Allow execution device/explicit BF16 and run name changes only."""
    values = []
    for config in (original, cpu):
        item = config.model_dump(mode='json')
        for key in ('name', 'loaded_configs'):
            item.pop(key)
        for key in ('device', 'dtype'):
            item['judge'].pop(key)
        for name, spec in item['verifiers'].items():
            for model in spec['models'].values():
                for key in ('device', 'dtype'):
                    model.pop(key)
            if name == 'alignscore':
                spec['options'].pop('device', None)
        values.append(item)
    if digest(values[0]) != digest(values[1]):
        raise ValueError('CPU fork changes more than device/precision/run name')


def baseline_files(baseline):
    return {str(baseline / name): file_hash(baseline / name) for name in (
        'manifest.json', 'completion.json', 'predictions.jsonl', 'metrics.json')}


def initialize(config_path):
    cpu = load_config(config_path)
    original = load_config(ROOT / 'configs/cluster_pilot_1024.yaml')
    compatible_method(original, cpu)
    original_run, examples, _ = pilot_inputs(original, ORIGINAL)
    state = json.loads((original_run / 'pilot_state.json').read_text())
    baseline = Path(state['judge_only_run'])
    rows = read_jsonl(baseline / 'predictions.jsonl')
    if len(rows) != len(examples) or {r['example_id'] for r in rows} != {e.id for e in examples}:
        raise ValueError('Incomplete original baseline')
    if RECEIPT.exists():
        saved = json.loads(RECEIPT.read_text())
        if saved['config_sha256'] != file_hash(Path(config_path)):
            raise ValueError('Existing CPU continuation has another config')
        return saved
    lock = resolve_models(cpu)
    original_manifest = json.loads((ORIGINAL / 'manifest.json').read_text())
    run = create_run(cpu, 'pilot', original_manifest['inputs'], lock | {'judge_adapter_files': adapter_identity(None)})
    protected = baseline_files(baseline)
    inheritance = {
        'original_pilot': str(ORIGINAL), 'original_pilot_manifest_sha256': file_hash(ORIGINAL / 'manifest.json'),
        'original_baseline': str(baseline), 'original_baseline_files': protected,
        'baseline_config': json.loads((baseline / 'manifest.json').read_text())['config'],
        'ensemble_config': cpu.model_dump(mode='json'),
        'reason': 'User requested GPU or CPU production start by 03:00 Europe/Berlin on 2026-11-30.',
        'hardware_comparison': 'Inherited J0 ran on A6000; CPU JE uses explicit BF16. Hardware/kernels differ; this is recorded, not claimed numerically identical.',
        'original_results_modified': False,
    }
    write_json(run / 'baseline_inheritance.json', inheritance)
    write_json(run / 'pilot_state.json', {
        'phase': 'judge_only_complete', 'judge_only_run': str(baseline),
        'stage_seconds': {}, 'inherited_baseline': str(run / 'baseline_inheritance.json')})
    snapshots = run / 'fallback_orchestration_snapshot'
    snapshots.mkdir()
    for p in (ROOT / 'operations/cpu_fallback.py', ROOT / 'operations/cpu_fallback_stage.sh', Path(config_path)):
        shutil.copy2(p, snapshots / p.name)
    saved = {'pilot_run': str(run), 'config': str(Path(config_path).resolve()),
             'config_sha256': file_hash(Path(config_path)), 'original_pilot': str(ORIGINAL),
             'original_j0': str(baseline), 'baseline_files': protected}
    write_json(RECEIPT, saved)
    write_json(ORIGINAL / 'cpu_fallback_pointer.json', {'receipt': str(RECEIPT), **saved})
    return saved


def load_receipt():
    receipt = json.loads(RECEIPT.read_text())
    if file_hash(Path(receipt['config'])) != receipt['config_sha256']:
        raise ValueError('CPU continuation configuration changed')
    for filename, expected in receipt['baseline_files'].items():
        if file_hash(Path(filename)) != expected:
            raise ValueError('Protected original baseline changed: ' + filename)
    run = Path(receipt['pilot_run'])
    for p in (ROOT / 'operations/cpu_fallback.py', ROOT / 'operations/cpu_fallback_stage.sh', Path(receipt['config'])):
        if file_hash(p) != file_hash(run / 'fallback_orchestration_snapshot' / p.name):
            raise ValueError('CPU orchestration changed during continuation')
    return receipt, load_config(receipt['config'])


def import_parts(config, destination, names):
    original_config = load_config(ROOT / 'configs/cluster_pilot_1024.yaml')
    _, examples, _ = pilot_inputs(original_config, ORIGINAL)
    lock = resolve_models(config)
    target_manifest = json.loads((destination / 'manifest.json').read_text())
    original_manifest = json.loads((ORIGINAL / 'manifest.json').read_text())
    by_id = {e.id: e for e in examples}
    imports = destination / 'imported_original_receipts'
    imports.mkdir(exist_ok=True)
    for source in sorted((ORIGINAL / 'signal_parts').glob('*.manifest.json')):
        receipt = json.loads(source.read_text())
        name = receipt['verifier']
        if name not in names:
            continue
        if receipt['pilot_identity'] != original_manifest['identity']:
            raise ValueError('Foreign original signal receipt')
        count, index = receipt['num_shards'], receipt['shard_index']
        expected_ids = [e.id for e in examples[index::count]]
        data = source.with_name(source.name.replace('.manifest.json', '.jsonl'))
        if receipt['example_ids'] != expected_ids or file_hash(data) != receipt['sha256']:
            raise ValueError('Changed original signal data')
        saved = receipt['identity']
        current = signal_identity(config, lock, name, saved.get('worker'))
        if not compatible_identity(saved, current, True):
            raise ValueError('Imported signal is not compatible with this CPU profile: ' + name)
        rows = read_jsonl(data)
        if [r['example_id'] for r in rows] != expected_ids:
            raise ValueError('Original signal IDs changed')
        for row in rows:
            e = by_id[row['example_id']]
            if row['input_hash'] != digest({'input': e.judge_input(), 'sentences': sentences(e)}):
                raise ValueError('Original signal input changed')
        target = destination / 'signal_parts' / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source, imports / source.name)
        shutil.copy2(data, target.with_name(target.name.replace('.manifest.json', '.jsonl')))
        transported = dict(receipt)
        transported['pilot_identity'] = target_manifest['identity']
        transported['imported_from'] = {'original_receipt': str(source), 'receipt_sha256': file_hash(source),
                                      'original_pilot_identity': original_manifest['identity'],
                                      'unchanged_data_sha256': receipt['sha256']}
        write_json(target, transported)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['init', 'score', 'judge'])
    parser.add_argument('--config', default=str(ROOT / 'operations/cpu_fallback.yaml'))
    parser.add_argument('--name')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--import-all', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('CPU continuation must run in a CPU Slurm allocation')
    if args.stage == 'init':
        print(json.dumps(initialize(args.config)), flush=True)
        return
    receipt, config = load_receipt()
    run = Path(receipt['pilot_run'])
    if args.stage == 'score':
        output = score_pilot_parts(config, run, [args.name], args.shard_index, args.num_shards)
        print(json.dumps(output), flush=True)
    else:
        names = config.conditions['JE'] if args.import_all else ['entities', 'qafacteval']
        import_parts(config, run, names)
        run_pilot(config, resume_run=str(run), use_signal_parts=True)
        comparison_path = run / 'comparison.json'
        comparison = json.loads(comparison_path.read_text())
        comparison['execution_deviation'] = json.loads((run / 'baseline_inheritance.json').read_text())
        write_json(comparison_path, comparison)
    load_receipt()  # Assert protected J0 and orchestration remain unchanged.


if __name__ == '__main__':
    main()
