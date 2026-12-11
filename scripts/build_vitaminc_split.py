#!/usr/bin/env python3
"""Build a canonical Example JSONL from pinned official VitaminC splits."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factcheck.adapters.vitaminc import (  # noqa: E402
    filter_vitaminc_rows,
    sample_vitaminc_partition,
    vitaminc_example,
)
from factcheck.data import validate_splits  # noqa: E402
from factcheck.io import file_hash, read_jsonl, write_json, write_jsonl  # noqa: E402
from factcheck.resources import download  # noqa: E402
from factcheck.schema import Example, Split  # noqa: E402

SPLIT_NAMES = {
    "train": Split.TRAIN,
    "validation": Split.VALIDATION,
    "development": Split.DEVELOPMENT,
    "test": Split.TEST,
    "external_transfer": Split.TRANSFER,
}


def load_spec(path: Path, profile: str) -> dict:
    spec = yaml.safe_load(path.read_text())
    profiles = spec["profiles"]
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}; choose from {sorted(profiles)}")
    return spec, profiles[profile]


def locked_rows(config_root: Path, lock_rel: str, cache_dir: Path) -> list[dict]:
    lock = json.loads((config_root / lock_rel).read_text())
    destination = cache_dir / lock["path"]
    download(lock["url"], destination, lock["sha256"])
    return read_jsonl(destination)


def partition_manifest(name: str, rows: list[dict], examples: list[Example]) -> dict:
    cases = {r["case_id"] for r in rows}
    pages = {r["page"] for r in rows}
    labels = Counter(e.gold.label for e in examples)
    return {
        "partition": name,
        "rows": len(rows),
        "cases": len(cases),
        "pages": len(pages),
        "labels": dict(labels),
    }


def build(profile_entries: dict, spec: dict, project_root: Path, cache_dir: Path) -> tuple[list[Example], dict]:
    revision_type = spec.get("filter_revision_type", "real")
    seed = int(spec["seed"])
    selected_case_ids: dict[str, set[str]] = {}
    examples: list[Example] = []
    parts: dict[str, dict] = {}

    for part_name, entry in profile_entries.items():
        if part_name not in SPLIT_NAMES:
            raise ValueError(f"Unsupported partition name: {part_name}")
        rows = locked_rows(project_root, entry["lock"], cache_dir)
        rows = filter_vitaminc_rows(rows, revision_type=revision_type)
        disjoint = entry.get("disjoint_from")
        if disjoint:
            excluded = selected_case_ids.get(disjoint)
            if not excluded:
                raise ValueError(f"{part_name}: disjoint_from={disjoint!r} but that partition was not built first")
            rows = [r for r in rows if r["case_id"] not in excluded]
        part_seed = seed + sum(ord(c) for c in part_name)
        chosen = sample_vitaminc_partition(rows, entry.get("rows"), part_seed)
        if not chosen:
            raise ValueError(f"{part_name}: no rows selected")
        selected_case_ids[part_name] = {r["case_id"] for r in chosen}
        original = json.loads((project_root / entry["lock"]).read_text())["path"].replace(".jsonl", "")
        split = SPLIT_NAMES[part_name]
        batch = [vitaminc_example(r, original_split=original, split=split) for r in chosen]
        examples.extend(batch)
        parts[part_name] = partition_manifest(part_name, chosen, batch)

    for a, cases_a in selected_case_ids.items():
        for b, cases_b in selected_case_ids.items():
            if a >= b:
                continue
            overlap = cases_a & cases_b
            if overlap:
                raise ValueError(f"case_id overlap between {a} and {b}: {len(overlap)} cases")

    validate_splits(examples)
    manifest = {
        "dataset": "VitaminC",
        "revision": spec["revision"],
        "seed": seed,
        "filter_revision_type": revision_type,
        "partitions": parts,
        "note": "Subsampled inside official HF files; case_id groups kept intact.",
    }
    return examples, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        default="data/vitaminc_split_spec.yaml",
        help="Split specification (profiles with row budgets per official file)",
    )
    parser.add_argument("--profile", default="thesis_default", help="Profile name inside the spec")
    parser.add_argument(
        "--output",
        default="data/vitaminc_thesis.jsonl",
        help="Canonical Example JSONL for data.custom_jsonl",
    )
    parser.add_argument(
        "--manifest",
        default="data/vitaminc_thesis.split_manifest.json",
        help="Human-readable split manifest (not the runtime dataset_manifest.json)",
    )
    parser.add_argument(
        "--cache-dir",
        default="artifacts/vitaminc_upstream",
        help="Download cache for official jsonl files",
    )
    args = parser.parse_args()
    project_root = ROOT
    spec, profile_entries = load_spec(project_root / args.spec, args.profile)
    examples, manifest = build(profile_entries, spec, project_root, project_root / args.cache_dir)
    manifest["profile"] = args.profile
    manifest["output_sha256"] = None
    out = project_root / args.output
    write_jsonl(out, examples)
    manifest["output_sha256"] = file_hash(out)
    manifest["example_count"] = len(examples)
    write_json(project_root / args.manifest, manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()