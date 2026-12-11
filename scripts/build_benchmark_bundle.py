#!/usr/bin/env python3
"""Merge benchmark adapters into one canonical Example JSONL for factcheck prepare."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factcheck.adapters.build import build_examples  # noqa: E402
from factcheck.data import validate_splits  # noqa: E402
from factcheck.io import file_hash, write_json, write_jsonl  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        default="data/benchmark_bundle.yaml",
        help="YAML file listing sources (see data/benchmark_bundle.example.yaml)",
    )
    parser.add_argument("--output", default="data/benchmark_bundle.jsonl")
    parser.add_argument("--manifest", default="data/benchmark_bundle.manifest.json")
    args = parser.parse_args()

    spec_path = ROOT / args.spec
    bundle_spec = yaml.safe_load(spec_path.read_text())
    examples = build_examples(bundle_spec["sources"], ROOT)
    validate_splits(examples)

    out = ROOT / args.output
    write_jsonl(out, examples)
    manifest = {
        "spec": str(spec_path.relative_to(ROOT)),
        "output_sha256": file_hash(out),
        "example_count": len(examples),
        "by_dataset": dict(Counter(e.dataset for e in examples)),
        "by_split": dict(Counter(e.split.value for e in examples)),
    }
    write_json(ROOT / args.manifest, manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()