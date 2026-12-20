#!/usr/bin/env python
"""Rebuild artifacts/features/<split>.jsonl (+ manifest) from exported per-verifier signal files.

For when the original feature file is gone but the signals were exported
(artifacts/exports/verifier/<verifier>/<split>/<dataset>.jsonl). The signals are copied unchanged.
input_hash is verified against the current prepared examples. The manifest identities are computed
for the *current* code/environment (so load_features' stale check passes) and the manifest is
marked `imported_from_exports`; each signal keeps its original provenance.identity_sha256.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from factcheck.config import load_config  # noqa: E402
from factcheck.data import load_examples  # noqa: E402
from factcheck.io import digest, file_hash, read_jsonl, write_json, write_jsonl  # noqa: E402
from factcheck.resources import resolve_models  # noqa: E402
from factcheck.schema import Signal  # noqa: E402
from factcheck.verifiers.base import signal_identity  # noqa: E402
from factcheck.verifiers.units import sentences  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/vast.yaml")
    p.add_argument("--split", default="test")
    p.add_argument("--exports", required=True, help="directory containing <verifier>/<split>/<dataset>.jsonl")
    p.add_argument("--datasets", nargs="+", required=True, help="file stems, e.g. ragtruth")
    p.add_argument("--export-split", help="split directory name in exports (default: --split; dev for development)")
    args = p.parse_args()
    config = load_config(args.config)
    lock = resolve_models(config)
    examples = [e for e in load_examples(config, args.split) if e.dataset.lower() in {d.lower() for d in args.datasets}]
    names = sorted(config.verifiers)
    split_dir = args.export_split or args.split
    exported = {}
    for name in names:
        rows = {}
        for ds in args.datasets:
            f = Path(args.exports) / name / split_dir / f"{ds}.jsonl"
            rows.update({r["example_id"]: r for r in read_jsonl(f)})
        exported[name] = rows
    features, missing = [], []
    for e in examples:
        input_hash = digest({"input": e.judge_input(), "sentences": sentences(e)})
        sigs = {}
        for name in names:
            r = exported[name].get(e.id)
            if r is None:
                missing.append((name, e.id))
                continue
            if r.get("input_hash") not in (None, input_hash):
                raise SystemExit(f"input_hash mismatch for {name} {e.id}: export is for different input")
            sigs[name] = Signal.model_validate(r["signal"]).model_dump(mode="json")
        features.append({"example_id": e.id, "input_hash": input_hash, "signals": sigs})
    if missing:
        raise SystemExit(f"{len(missing)} missing signals, e.g. {missing[:3]}")
    path = config.path(config.artifacts_dir) / "features" / f"{args.split}.jsonl"
    write_jsonl(path, features)
    identities = {n: signal_identity(config, lock, n) for n in names}
    write_json(
        path.with_suffix(".manifest.json"),
        {
            "sha256": file_hash(path),
            "identities": identities,
            "example_ids": [e.id for e in examples],
            "imported_from_exports": {"exports": str(args.exports), "datasets": args.datasets},
        },
    )
    print(f"wrote {path} ({len(features)} examples, {len(names)} verifiers)")


if __name__ == "__main__":
    main()
