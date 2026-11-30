"""Lossless source-cache snapshots and explicit CPU/GPU producer provenance."""
import copy
import hashlib
import json
from pathlib import Path
import sqlite3


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(''.join(canonical(row) + '\n' for row in rows))
    temporary.replace(path)


def input_hash(example):
    return digest({'input': {'claim': example['claim'], 'source': example['evidence']},
                   'sentences': example.get('sentences') or [example['claim']]})


def cache_key(example, identity):
    return digest({'input': {'claim': example['claim'], 'source': example['evidence']},
                   'sentences': example.get('sentences') or [example['claim']], 'identity': identity})


def map_cache(examples, identity, cached):
    producer = digest(identity)
    for key, signal in cached.items():
        if (signal['provenance']['cache_key'] != key
                or signal['provenance']['identity_sha256'] != producer
                or signal['name'] != 'refchecker' or signal['status'] == 'error'):
            raise ValueError('Cache producer/key/status mismatch')
    rows = []
    used = set()
    for example in examples:
        key = cache_key(example, identity)
        if key in cached:
            signal = cached[key]
            rows.append({'example_id': example['id'], 'input_hash': input_hash(example),
                         'signal': signal, 'producer': producer,
                         'original_signal_sha256': digest(signal), 'original_cache_key': key})
            used.add(key)
    if used != set(cached):
        raise ValueError('Source cache contains entries outside its exact assigned inputs')
    return rows


def snapshot_cpu(root, work, tag):
    init = json.loads((work / 'init.json').read_text())
    source = Path(init['cpu_run'])
    examples = read_jsonl(root / 'artifacts/data/pilot_evaluation.jsonl')
    manifest = json.loads((source / 'manifest.json').read_text())
    if (sha(root / 'artifacts/data/pilot_evaluation.jsonl') != manifest['inputs']['data']
            or [e['id'] for e in examples] != manifest['inputs']['example_ids']):
        raise ValueError('Original pilot input/version changed')
    template = json.loads((root / 'artifacts/cluster/cpu-fallback-probe-1092071.json').read_text())['stages']['refchecker']['identity']
    all_rows, producers = [], {}
    for index in range(2):
        identity = copy.deepcopy(template)
        identity['environment']['platform'] = init['cpu_platforms'][str(index)]
        original = source / 'signal_parts' / f'refchecker.2.{index}.sqlite'
        target = work / 'snapshots' / f'{tag}-refchecker-{index}.sqlite'
        target.parent.mkdir(exist_ok=True)
        src = sqlite3.connect(original.as_uri() + '?mode=ro', uri=True, timeout=10)
        dst = sqlite3.connect(target)
        src.backup(dst)
        dst.close(); src.close()
        dst = sqlite3.connect(target.as_uri() + '?mode=ro', uri=True)
        cached = {key: json.loads(payload) for key, payload in dst.execute('SELECT key,payload FROM items')}
        dst.close()
        rows = map_cache(examples[index::2], identity, cached)
        producer = digest(identity)
        producers[producer] = {'identity': identity, 'device': 'cpu', 'shard': index,
                               'original_cache': str(original), 'snapshot': str(target),
                               'snapshot_sha256': sha(target), 'retained_examples': len(rows)}
        all_rows.extend(rows)
    by_id = {r['example_id']: r for r in all_rows}
    if len(by_id) != len(all_rows):
        raise ValueError('Overlapping CPU shards')
    rows = [by_id[e['id']] for e in examples if e['id'] in by_id]
    path = work / f'{tag}-cpu-rows.jsonl'
    write_jsonl(path, rows)
    record = {'rows': str(path), 'sha256': sha(path), 'count': len(rows),
              'example_ids': [r['example_id'] for r in rows], 'producers': producers,
              'data_sha256': manifest['inputs']['data']}
    write_json(work / f'{tag}-cpu-snapshot.json', record)
    return record


def completed_signals(root, cpu_run, original_run, examples):
    signals = {e['id']: {} for e in examples}
    identities, ledger = {}, {}
    expected = {e['id']: e for e in examples}
    for name in ('minicheck', 'alignscore', 'similarity', 'entities', 'qafacteval'):
        source = original_run if name in {'entities', 'qafacteval'} else cpu_run
        count = 8 if name == 'qafacteval' else 1
        parent = json.loads((source / 'manifest.json').read_text())['identity']
        for index in range(count):
            path = source / 'signal_parts' / f'{name}.{count}.{index}.manifest.json'
            receipt = json.loads(path.read_text())
            data = path.with_name(path.name.replace('.manifest.json', '.jsonl'))
            rows = read_jsonl(data)
            ids = [e['id'] for e in examples[index::count]]
            if (receipt['pilot_identity'] != parent or sha(data) != receipt['sha256']
                    or receipt['example_ids'] != ids or [r['example_id'] for r in rows] != ids):
                raise ValueError('Completed feature source changed: ' + str(path))
            identities.setdefault(name, receipt['identity'])
            producer = digest(receipt['identity'])
            ledger[producer] = {'identity': receipt['identity'], 'receipt': str(path),
                                'receipt_sha256': sha(path), 'data_sha256': receipt['sha256']}
            for row in rows:
                eid = row['example_id']
                if row['input_hash'] != input_hash(expected[eid]) or name in signals[eid]:
                    raise ValueError('Completed feature input mismatch/duplicate')
                if row['signal']['name'] != name or row['signal']['status'] == 'error':
                    raise ValueError('Invalid completed signal')
                signals[eid][name] = row['signal']
    return signals, identities, ledger


def combine_refchecker(examples, cpu_rows, gpu_signals, gpu_producer):
    cpu = {r['example_id']: r for r in cpu_rows}
    if len(cpu) != len(cpu_rows) or set(cpu) & set(gpu_signals):
        raise ValueError('Duplicate or overwritten completed CPU result')
    expected = {e['id'] for e in examples}
    if set(cpu) | set(gpu_signals) != expected:
        raise ValueError('Incomplete/mismatched RefChecker coverage')
    output, assignment = {}, {}
    for example in examples:
        eid = example['id']
        if eid in cpu:
            row = cpu[eid]
            if row['input_hash'] != input_hash(example) or digest(row['signal']) != row['original_signal_sha256']:
                raise ValueError('Original CPU signal was changed')
            output[eid], assignment[eid] = row['signal'], row['producer']
        else:
            signal = gpu_signals[eid]
            if signal['name'] != 'refchecker' or signal['status'] == 'error' or signal['provenance']['identity_sha256'] != gpu_producer:
                raise ValueError('Invalid GPU producer/result')
            output[eid], assignment[eid] = signal, gpu_producer
    return output, assignment
