"""Real-model integration checks on ten fixed VitaminC validation examples.

Run each verifier in a fresh process. These checks never modify pilot data,
fit thresholds, or claim to measure verifier quality on ten examples.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import traceback
from collections import Counter
from pathlib import Path

from factcheck.config import load_config
from factcheck.data import load_examples, vitaminc_example
from factcheck.io import digest, file_hash, read_jsonl, write_json, write_jsonl
from factcheck.prompts import parse_judgment, prompt_messages
from factcheck.models import HFJudge
from factcheck.resources import download, resolve_models
from factcheck.runtime import code_identity, environment, seed_all
from factcheck.schema import Example, LABELS, Signal, Split
from factcheck.verifiers.base import score_examples, signal_identity


def sample(config, root):
    target = root / "examples.jsonl"
    manifest_path = root / "sample_manifest.json"
    source_lock = json.loads(config.path("data/readiness_source.lock.json").read_text())
    pilot = load_examples(config, "pilot_evaluation")
    pilot_groups = {e.group_id for e in pilot}
    pilot_inputs = {digest(e.judge_input()) for e in pilot}
    if target.exists():
        manifest = json.loads(manifest_path.read_text())
        if file_hash(target) != manifest["examples_sha256"]:
            raise ValueError("Readiness sample has changed")
        selected = [Example.model_validate(x) for x in read_jsonl(target)]
        if manifest["source_sha256"] != source_lock["sha256"]:
            raise ValueError("Readiness source revision changed")
        if any(e.group_id in pilot_groups or digest(e.judge_input()) in pilot_inputs for e in selected):
            raise ValueError("Readiness examples overlap current pilot")
        return selected
    url = source_lock["url"]
    raw = root / "dev.jsonl"
    download(url, raw, source_lock["sha256"])
    candidates = [
        vitaminc_example(row, original_split="dev").model_copy(update={"split": Split.DEVELOPMENT})
        for row in read_jsonl(raw)
        if row["revision_type"] == "real"
    ]
    candidates.sort(key=lambda e: e.id)
    random.Random(config.seed).shuffle(candidates)
    selected = []
    groups = set()
    for label, count in zip(LABELS, (4, 3, 3)):
        eligible = (
            e
            for e in candidates
            if e.gold.label == label
            and e.group_id not in pilot_groups
            and digest(e.judge_input()) not in pilot_inputs
        )
        for e in eligible:
            if e.group_id in groups:
                continue
            selected.append(e)
            groups.add(e.group_id)
            if sum(x.gold.label == label for x in selected) == count:
                break
    if len(selected) != 10:
        raise ValueError("Could not select ten independent real validation examples")
    write_jsonl(target, selected)
    write_json(
        manifest_path,
        {
            "source_url": url,
            "revision": source_lock["revision"],
            "source_sha256": file_hash(raw),
            "examples_sha256": file_hash(target),
            "seed": config.seed,
            "label_counts": dict(Counter(e.gold.label for e in selected)),
            "selected_ids": [e.id for e in selected],
            "source_split": "dev",
            "revision_type": "real",
            "excluded_pilot_pages": True,
            "purpose": "Technical real-model checks only; not pilot results or threshold fitting",
        },
    )
    return selected


def main(argv=None):
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("--verifier")
    p.add_argument("--judge", choices=["J0", "JE"])
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--assemble", action="store_true")
    p.add_argument(
        "--all", action="store_true", help="Both judge conditions and all verifiers in one process"
    )
    args = p.parse_args(argv)
    config = load_config(args.config)
    root = config.path(config.artifacts_dir) / "readiness"
    root.mkdir(parents=True, exist_ok=True)
    examples = sample(config, root)
    if args.all:
        # Keep the imported Transformers registry warm on the shared filesystem,
        # while model.close() still frees each model before the following stage.
        stages = [["--judge", "J0"]]
        stages += [["--verifier", name] for name in config.conditions[config.evaluation["pilot_ensemble"]]]
        stages += [["--assemble"], ["--judge", "JE"]]
        for stage in stages:
            print(f"Readiness stage: {' '.join(stage)}", flush=True)
            main(["--config", args.config, *stage])
        return
    if args.prepare:
        print(f"Prepared {len(examples)} real validation examples outside pilot pages", flush=True)
        return
    if args.judge:
        rows = []
        names = config.conditions[args.judge]
        signals = {e.id: {} for e in examples}
        for name in names:
            for row in read_jsonl(root / f"{name}.signals.jsonl"):
                signals[row["example_id"]][name] = Signal.model_validate(row["signal"])
        if any(set(signals[e.id]) != set(names) for e in examples):
            raise ValueError("Incomplete signals for judge check")
        seed_all(config.seed, config.deterministic_algorithms)
        judge = HFJudge(config.judge)
        try:
            for e in examples:
                messages = prompt_messages(
                    config.path(config.prompt).read_text(),
                    e,
                    signals[e.id],
                    config.prompt_signal_scales,
                    config.prompt_score_normalization,
                )
                raw = judge.generate(messages)
                row = {"example_id": e.id, "condition": args.judge, "messages": messages, "raw": raw}
                try:
                    parsed = parse_judgment(raw["text"], {x.id for x in e.evidence})
                    row.update(schema_valid=not raw.get("truncated", False), parsed=parsed.model_dump())
                except (ValueError, TypeError) as exc:
                    row.update(schema_valid=False, error=str(exc))
                rows.append(row)
                write_jsonl(root / f"judge_{args.judge}.jsonl", rows)
                print(
                    f"Judge {args.judge}: {len(rows)}/{len(examples)}, schema_valid={row['schema_valid']}",
                    flush=True,
                )
        finally:
            judge.close()
        report = {
            "condition": args.judge,
            "examples": len(rows),
            "valid_outputs": sum(r["schema_valid"] for r in rows),
            "sample_sha256": file_hash(root / "examples.jsonl"),
            "code": code_identity(Path(config.project_root)),
            "environment": environment(),
        }
        report["status"] = "passed" if report["valid_outputs"] == len(examples) else "failed"
        write_json(root / f"judge_{args.judge}.report.json", report)
        if report["status"] != "passed":
            raise SystemExit(1)
        return
    if args.assemble:
        names = config.conditions[config.evaluation["pilot_ensemble"]]
        lock = resolve_models(config)
        all_signals = {e.id: {} for e in examples}
        summaries = {}
        for name in names:
            summaries[name] = json.loads((root / f"{name}.report.json").read_text())
            if summaries[name]["status"] != "passed":
                raise ValueError(f"{name} is not ready")
            if summaries[name]["sample_sha256"] != file_hash(root / "examples.jsonl"):
                raise ValueError(f"{name}: report belongs to another sample")
            identity = summaries[name]["identity"]
            if digest(signal_identity(config, lock, name, identity.get("worker"))) != digest(identity):
                raise ValueError(f"{name}: stale check after configuration/code/environment change")
            signal_path = root / f"{name}.signals.jsonl"
            if summaries[name]["signals_sha256"] != file_hash(signal_path):
                raise ValueError(f"{name}: signal file changed")
            rows = read_jsonl(signal_path)
            if len(rows) != len(examples) or {r["example_id"] for r in rows} != set(all_signals):
                raise ValueError(f"{name}: wrong readiness example IDs")
            for row in rows:
                all_signals[row["example_id"]][name] = Signal.model_validate(row["signal"])
        prompts = []
        for e in examples:
            signals = all_signals[e.id]
            if set(signals) != set(names):
                raise ValueError(f"Incomplete signals for {e.id}")
            messages = prompt_messages(
                config.path(config.prompt).read_text(),
                e,
                signals,
                config.prompt_signal_scales,
                config.prompt_score_normalization,
            )
            payload = json.loads(messages[1]["content"])
            assert set(payload) == {"claim", "source", "verifier_signals"}
            assert all(set(v) == {"score", "scale"} for v in payload["verifier_signals"].values())
            prompts.append({"example_id": e.id, "messages": messages})
        write_jsonl(root / "ensemble_prompts.jsonl", prompts)
        write_json(
            root / "report.json",
            {
                "status": "passed",
                "examples": len(examples),
                "verifiers": summaries,
                "sample_sha256": file_hash(root / "examples.jsonl"),
                "prompt_projection_checked": True,
                "code": code_identity(Path(config.project_root)),
                "environment": environment(),
                "note": "Operational checks, not a quality evaluation",
            },
        )
        print("All verifier checks and compact prompt projection passed", flush=True)
        return
    if args.verifier not in config.verifiers:
        p.error("Specify --prepare, --assemble, --judge CONDITION or --verifier NAME")
    name = args.verifier
    started = time.monotonic()
    report = {
        "verifier": name,
        "examples": len(examples),
        "status": "running",
        "sample_sha256": file_hash(root / "examples.jsonl"),
    }
    write_json(root / f"{name}.report.json", report)
    try:
        lock = resolve_models(config)
        signals, identities = score_examples(config, examples, lock, [name])
        rows = [
            {
                "example_id": e.id,
                "gold_label": e.gold.label,
                "signal": signals[e.id][name].model_dump(mode="json"),
            }
            for e in examples
        ]
        write_jsonl(root / f"{name}.signals.jsonl", rows)
        counts = Counter(r["signal"]["status"] for r in rows)
        report.update(
            status="passed" if counts["error"] == 0 and counts["ok"] > 0 else "failed",
            statuses=dict(counts),
            identity=identities[name],
            signals_sha256=file_hash(root / f"{name}.signals.jsonl"),
            scores=[r["signal"]["score"] for r in rows],
        )
    except Exception as exc:
        traceback.print_exc()
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    report["elapsed_seconds"] = time.monotonic() - started
    write_json(root / f"{name}.report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "identity"}), flush=True)
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
