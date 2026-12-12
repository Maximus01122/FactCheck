from __future__ import annotations

import json
import random

from .io import file_hash, read_jsonl, write_json, write_jsonl
from .schema import Example, Split


def validate_splits(examples: list[Example]):
    if len({e.id for e in examples}) != len(examples):
        raise ValueError("Duplicate example IDs")


def grouped_partition(examples: list[Example], seed: int, validation_fraction: float = 0.1):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    keys = sorted({e.group_id for e in examples})
    random.Random(seed).shuffle(keys)
    if len(keys) < 2:
        raise ValueError("At least two independent groups are required for train/validation")
    count = max(1, min(len(keys) - 1, round(len(keys) * validation_fraction)))
    validation = set(keys[:count])
    return [
        e.model_copy(update={"split": Split.VALIDATION if e.group_id in validation else Split.TRAIN})
        for e in examples
    ]


from .adapters.vitaminc import (  # noqa: F401 re-export
    filter_vitaminc_rows,
    sample_complete_cases,
    sample_vitaminc_partition,
    vitaminc_example,
)


def prepare(config):
    out = config.path(config.artifacts_dir) / "data"
    if not config.data.get("custom_jsonl"):
        raise ValueError(
            "No prepared data: set data.custom_jsonl to a canonical Example JSONL "
            "(e.g. build with scripts/build_benchmark_bundle.py). See planning/README.md."
        )
    path = config.path(config.data["custom_jsonl"])
    examples = [Example.model_validate(x) for x in read_jsonl(path)]
    inputs = {str(path): file_hash(path)}
    validate_splits(examples)
    counts, hashes = {}, {}
    for split in Split:
        rows = [e for e in examples if e.split == split]
        path_out = out / f"{split.value}.jsonl"
        write_jsonl(path_out, rows)
        counts[split.value] = {"examples": len(rows), "groups": len({e.group_id for e in rows})}
        hashes[path_out.name] = file_hash(path_out)
    write_json(
        out / "dataset_manifest.json",
        {
            "seed": config.seed,
            "inputs": inputs,
            "data_configuration": config.data,
            "counts": counts,
            "files": hashes,
            "note": "Partition files derived from data.custom_jsonl; run prepare again after any change.",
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