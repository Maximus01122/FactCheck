"""Compute CPU signal parts from immutable pilot inputs while J0 is still running.

This orchestration entry point lives outside the frozen experiment source paths.
It calls the unchanged scorer and emits the original signal-part format. Its own
source hashes are recorded separately; no manifest, completion flag or J0 result
is changed to satisfy a guard.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from factcheck.config import load_config
from factcheck.data import load_examples
from factcheck.io import digest, file_hash, read_jsonl, write_json, write_jsonl
from factcheck.models import adapter_identity
from factcheck.resources import resolve_models
from factcheck.runtime import create_run, environment
from factcheck.verifiers.base import compatible_identity, score_examples, signal_identity
from factcheck.verifiers.units import sentences


def orchestration_sources():
    root = Path(__file__).parent
    return {name: file_hash(root / name) for name in ("parallel_cpu.py", "cluster_cpu_parallel.sh")}


def immutable_pilot_inputs(config, run):
    run = config.path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["kind"] != "pilot":
        raise ValueError("Expected a parent pilot run")
    lock = resolve_models(config)
    adapter = str(config.path(config.judge.adapter)) if config.judge.adapter else None
    # Keep the existing full configuration/source/software/model identity guard.
    create_run(
        config,
        "pilot",
        manifest["inputs"],
        lock | {"judge_adapter_files": adapter_identity(adapter)},
        resume=str(run),
    )
    examples = load_examples(config, "pilot_evaluation")
    data = config.path(config.artifacts_dir) / "data"
    if (
        file_hash(data / "pilot_evaluation.jsonl") != manifest["inputs"]["data"]
        or file_hash(data / "pilot_manifest.json") != manifest["inputs"]["sample_manifest"]
        or [e.id for e in examples] != manifest["inputs"]["example_ids"]
    ):
        raise ValueError("Pilot inputs changed")
    # J0 outputs and completion state are deliberately not inputs to a CPU verifier.
    return run, manifest, examples, lock


def score_cpu_part(config, run, name, shard_index=0, num_shards=1):
    if not 0 <= shard_index < num_shards:
        raise ValueError("Invalid shard index/count")
    spec = config.verifiers.get(name)
    ensemble = config.conditions[config.evaluation.get("pilot_ensemble", "JE")]
    if (
        name not in ensemble
        or spec is None
        or not spec.enabled
        or spec.backend not in {"entities", "qafacteval"}
        or (spec.backend == "qafacteval" and spec.options.get("cuda_device") != -1)
    ):
        raise ValueError("Select an enabled CPU-only entity or QAFactEval signal")
    run, manifest, examples, lock = immutable_pilot_inputs(config, run)
    subset = examples[shard_index::num_shards]
    if not subset:
        raise ValueError("Empty verifier shard")
    sources = orchestration_sources()
    stem = run / "signal_parts" / f"{name}.{num_shards}.{shard_index}"
    target, receipt_path = Path(str(stem) + ".jsonl"), Path(str(stem) + ".manifest.json")
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        saved = receipt["identity"]
        current = signal_identity(config, lock, name, saved.get("worker"))
        if (
            receipt["pilot_identity"] != manifest["identity"]
            or receipt["sha256"] != file_hash(target)
            or receipt["example_ids"] != [e.id for e in subset]
            or receipt["verifier"] != name
            or receipt["num_shards"] != num_shards
            or receipt["shard_index"] != shard_index
            or not compatible_identity(
                saved, current, config.evaluation.get("allow_feature_hardware_transfer", False)
            )
        ):
            raise ValueError("Existing CPU signal part changed")
        rows = read_jsonl(target)
        if [r["example_id"] for r in rows] != [e.id for e in subset] or any(
            row["input_hash"] != digest({"input": e.judge_input(), "sentences": sentences(e)})
            for row, e in zip(rows, subset)
        ):
            raise ValueError("Existing CPU signal inputs changed")
        return target
    worker_config = config.model_copy(update={"cache_path": str(stem) + ".sqlite"})
    signals, identities = score_examples(worker_config, subset, lock, [name])
    if sources != orchestration_sources():
        raise ValueError("Orchestration source changed during computation")
    write_jsonl(
        target,
        [
            {
                "example_id": e.id,
                "input_hash": digest({"input": e.judge_input(), "sentences": sentences(e)}),
                "signal": signals[e.id][name].model_dump(mode="json"),
            }
            for e in subset
        ],
    )
    write_json(
        receipt_path,
        {
            "pilot_identity": manifest["identity"],
            "verifier": name,
            "num_shards": num_shards,
            "shard_index": shard_index,
            "example_ids": [e.id for e in subset],
            "sha256": file_hash(target),
            "identity": identities[name],
            "producer_environment": environment(),
            "orchestration": {
                "source_files": sources,
                "policy": "CPU scores depend on frozen claim/source inputs, not on J0 completion",
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            },
        },
    )
    return target


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--config", default="configs/cluster_pilot_1024.yaml")
    p.add_argument("--run", required=True)
    p.add_argument("--verifier", required=True)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("Run in a CPU Slurm allocation with CUDA_VISIBLE_DEVICES empty")
    result = score_cpu_part(
        load_config(args.config), args.run, args.verifier, args.shard_index, args.num_shards
    )
    print(json.dumps({"signal_part": str(result)}), flush=True)


if __name__ == "__main__":
    main()
