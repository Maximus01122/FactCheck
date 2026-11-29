from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict

from .io import digest, file_hash, read_jsonl, write_json, write_jsonl
from .resources import download
from .schema import LABELS, Evidence, Example, Gold, Split


def normalized(text):
    return re.sub(r"\s+", " ", text).strip()


def evidence_identity(example: Example):
    return digest(sorted(normalized(e.text) for e in example.evidence))


def leakage_groups(examples: list[Example]) -> dict[str, str]:
    """Join explicit source groups and identical evidence, including differently named variants."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = root(parent[x])
        return parent[x]

    def union(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    for e in examples:
        union("group:" + e.group_id, "evidence:" + evidence_identity(e))
    return {e.id: root("group:" + e.group_id) for e in examples}


def validate_splits(examples: list[Example]):
    if len({e.id for e in examples}) != len(examples):
        raise ValueError("Duplicate example IDs")
    groups = leakage_groups(examples)
    assignments = defaultdict(set)
    for e in examples:
        assignments[groups[e.id]].add(e.split.value)
    bad = {g: sorted(s) for g, s in assignments.items() if len(s) > 1}
    if bad:
        raise ValueError(f"Evidence/variant leakage across partitions: {list(bad.items())[:5]}")


def grouped_partition(examples: list[Example], seed: int, validation_fraction: float = 0.1):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    groups = leakage_groups(examples)
    keys = sorted(set(groups.values()))
    random.Random(seed).shuffle(keys)
    if len(keys) < 2:
        raise ValueError("At least two independent groups are required for train/validation")
    count = max(1, min(len(keys) - 1, round(len(keys) * validation_fraction)))
    validation = set(keys[:count])
    return [
        e.model_copy(update={"split": Split.VALIDATION if groups[e.id] in validation else Split.TRAIN})
        for e in examples
    ]


def sample_complete_cases(rows: list[dict], size: int, seed: int) -> list[dict]:
    """Seeded exact-budget group subset: never cut a native contrastive case.

    This is deliberately a group sample, not uniform sampling of individual rows.
    Dynamic programming picks the first feasible subset in the shuffled case order.
    """
    if size <= 0 or size > len(rows):
        raise ValueError(f"Sample size {size} must be positive and no larger than {len(rows)} rows")
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"]].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    reachable = {0: None}
    for key in keys:
        width = len(groups[key])
        for previous in sorted(list(reachable), reverse=True):
            total = previous + width
            if total <= size and total not in reachable:
                reachable[total] = (previous, key)
        if size in reachable:
            break
    if size not in reachable:
        raise ValueError(f"Cannot select exactly {size} rows without splitting contrastive cases")
    selected = []
    remaining = size
    while remaining:
        remaining, key = reachable[remaining]
        selected.extend(groups[key])
    return sorted(selected, key=lambda r: r["unique_id"])


def vitaminc_example(row: dict, original_split: str = "test") -> Example:
    if row["label"] not in LABELS:
        raise ValueError(f"Unknown VitaminC label: {row['label']}")
    if not row["claim"].strip() or not row["evidence"].strip():
        raise ValueError(f"Empty VitaminC claim/source: {row['unique_id']}")
    return Example(
        id="VitaminC:" + row["unique_id"],
        dataset="VitaminC",
        source_id="VitaminC:" + row["page"],
        group_id="VitaminC:page:" + row["page"],
        split=Split.PILOT,
        claim=row["claim"],
        evidence=[Evidence(id="source", text=row["evidence"])],
        gold=Gold(label=row["label"], origin="VitaminC original claim-evidence annotation"),
        metadata={
            "original_split": original_split,
            "native_id": row["unique_id"],
            "case_id": row["case_id"],
            "page": row["page"],
            "wiki_revision_id": row.get("wiki_revision_id"),
            "revision_type": row["revision_type"],
        },
    )


def prepare(config):
    out = config.path(config.artifacts_dir) / "data"
    pilot_manifest = None
    if config.data.get("custom_jsonl"):
        path = config.path(config.data["custom_jsonl"])
        examples = [Example.model_validate(x) for x in read_jsonl(path)]
        inputs = {str(path): file_hash(path)}
    else:
        if config.data.get("provider") != "vitaminc" or config.data.get("source_split") != "test":
            raise ValueError("The current pilot uses only the VitaminC official test split")
        lock_path = config.path(config.data["source_lock"])
        source = json.loads(lock_path.read_text())
        if source["repo_id"] != "tals/vitaminc" or source["path"] != "test.jsonl":
            raise ValueError("VitaminC pilot source must be tals/vitaminc/test.jsonl")
        raw = config.path(config.artifacts_dir) / "raw" / "vitaminc_test" / "test.jsonl"
        download(source["url"], raw, source["sha256"])
        if file_hash(raw) != source["sha256"]:
            raise ValueError("VitaminC source checksum differs from the pinned revision")
        rows = read_jsonl(raw)
        if len({r["unique_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate VitaminC native IDs")
        types = config.data.get("revision_types", ["real"])
        if not types or set(types) - {"real", "synthetic"}:
            raise ValueError("Choose revision_types from real/synthetic")
        eligible = [r for r in rows if r["revision_type"] in types]
        size = config.data.get("sample_size", 1000)
        seed = config.data.get("sample_seed", config.seed)
        selected = sample_complete_cases(eligible, size, seed)
        examples = [vitaminc_example(r) for r in selected]
        if {e.gold.label for e in examples} != set(LABELS):
            raise ValueError("Pilot must include all three VitaminC labels; choose a larger sample")
        pilot_manifest = {
            "dataset": "VitaminC",
            "source_split": "test",
            "source": source,
            "seed": seed,
            "sample_size": len(examples),
            "revision_types": types,
            "sampling": "Seeded exact-size subset of whole native case_id groups; no label balancing",
            "population_rows": len(rows),
            "eligible_rows": len(eligible),
            "eligible_label_counts": dict(Counter(r["label"] for r in eligible)),
            "label_counts": dict(Counter(e.gold.label for e in examples)),
            "case_count": len({r["case_id"] for r in selected}),
            "page_count": len({r["page"] for r in selected}),
            "unique_input_pairs": len({digest(e.judge_input()) for e in examples}),
            "selected_records": [
                {
                    "id": e.id,
                    "case_id": e.metadata["case_id"],
                    "page": e.metadata["page"],
                    "original_split": e.metadata["original_split"],
                    "revision_type": e.metadata["revision_type"],
                    "label": e.gold.label,
                    "input_hash": digest(e.judge_input()),
                }
                for e in examples
            ],
            "note": "These official-test cases are consumed by the pilot and cannot later be claimed as untouched final test data. No training data are prepared.",
        }
        inputs = {str(lock_path): file_hash(lock_path), str(raw): file_hash(raw)}
    validate_splits(examples)
    counts, hashes = {}, {}
    for split in Split:
        rows = [e for e in examples if e.split == split]
        path = out / f"{split.value}.jsonl"
        write_jsonl(path, rows)
        counts[split.value] = {"examples": len(rows), "groups": len({e.group_id for e in rows})}
        hashes[path.name] = file_hash(path)
    if pilot_manifest:
        write_json(out / "pilot_manifest.json", pilot_manifest)
        hashes["pilot_manifest.json"] = file_hash(out / "pilot_manifest.json")
    write_json(
        out / "dataset_manifest.json",
        {
            "seed": config.seed,
            "inputs": inputs,
            "data_configuration": config.data,
            "counts": counts,
            "files": hashes,
            "note": "Only VitaminC test-origin pilot examples are prepared. No training/final evaluation is performed.",
        },
    )
    return counts


def load_examples(config, split: str) -> list[Example]:
    path = config.path(config.artifacts_dir) / "data" / f"{Split(split).value}.jsonl"
    manifest = json.loads((path.parent / "dataset_manifest.json").read_text())
    if manifest["data_configuration"] != config.data:
        raise ValueError("Prepared data configuration changed; run prepare again")
    if file_hash(path) != manifest["files"][path.name]:
        raise ValueError(f"Prepared data changed since preparation: {path}")
    rows = [Example.model_validate(x) for x in read_jsonl(path)]
    if any(e.split.value != split for e in rows):
        raise ValueError("Prepared partition contains examples with another split")
    return rows
