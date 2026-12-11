from __future__ import annotations

import random
from collections import defaultdict

from ..io import read_jsonl
from ..schema import LABELS, Evidence, Example, Gold, Split


def filter_vitaminc_rows(rows: list[dict], *, revision_type: str = "real") -> list[dict]:
    return [r for r in rows if r.get("revision_type") == revision_type]


def sample_complete_cases(rows: list[dict], size: int, seed: int) -> list[dict]:
    if size <= 0 or size > len(rows):
        raise ValueError(f"Sample size {size} must be positive and no larger than {len(rows)} rows")
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"]].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    reachable = {0: None}
    for key in keys:
        weight = len(groups[key])
        for total in sorted(reachable, reverse=True):
            nxt = total + weight
            if nxt > size or nxt in reachable:
                continue
            reachable[nxt] = (total, key)
            if nxt == size:
                break
        if size in reachable:
            break
    if size not in reachable:
        raise ValueError(
            f"Cannot draw {size} rows from {len(rows)} without splitting native case_id groups"
        )
    selected = []
    remaining = size
    while remaining:
        remaining, key = reachable[remaining]
        selected.extend(groups[key])
    return sorted(selected, key=lambda r: r["unique_id"])


def sample_vitaminc_partition(rows: list[dict], size: int | None, seed: int) -> list[dict]:
    if size is None:
        return sorted(rows, key=lambda r: r["unique_id"])
    return sample_complete_cases(rows, size, seed)


def vitaminc_example(row: dict, original_split: str = "test", *, split: Split = Split.TEST) -> Example:
    if row["label"] not in LABELS:
        raise ValueError(f"Unknown VitaminC label: {row['label']}")
    if not row["claim"].strip() or not row["evidence"].strip():
        raise ValueError(f"Empty VitaminC claim/source: {row['unique_id']}")
    return Example(
        id="VitaminC:" + row["unique_id"],
        dataset="VitaminC",
        source_id="VitaminC:" + row["page"],
        group_id="VitaminC:page:" + row["page"],
        split=split,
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


def load_vitaminc_jsonl(path, *, original_split: str = "unknown", split: Split | None = None) -> list[Example]:
    examples = []
    split_values = {s.value for s in Split}
    for row in read_jsonl(path):
        if isinstance(row.get("split"), str) and row["split"] in split_values and "dataset" in row:
            examples.append(Example.model_validate(row))
            continue
        part = split if split is not None else Split(row["split"]) if row.get("split") in split_values else None
        if part is None:
            raise ValueError("Raw VitaminC rows need split= or canonical Example JSONL")
        examples.append(vitaminc_example(row, original_split=original_split, split=part))
    return examples