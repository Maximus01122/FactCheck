from __future__ import annotations

import json
from pathlib import Path

from ..io import read_jsonl
from ..schema import Example, Split


def read_json(path: Path):
    return json.loads(path.read_text())


def read_jsonl_file(path: Path) -> list[dict]:
    return list(read_jsonl(path))


def join_evidence_blocks(blocks: list[tuple[str, str]], separator: str = "\n\n") -> list:
    from ..schema import Evidence

    return [Evidence(id=eid, text=text) for eid, text in blocks if text.strip()]


def map_split_name(name: str) -> Split:
    mapping = {
        "train": Split.TRAIN,
        "dev": Split.DEVELOPMENT,
        "development": Split.DEVELOPMENT,
        "validation": Split.VALIDATION,
        "val": Split.VALIDATION,
        "test": Split.TEST,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unknown split name: {name!r}")
    return mapping[key]


def ensure_unique_ids(examples: list[Example]) -> list[Example]:
    seen = set()
    for e in examples:
        if e.id in seen:
            raise ValueError(f"Duplicate example id: {e.id}")
        seen.add(e.id)
    return examples