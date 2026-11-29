"""Checkpointed verifier shards for one immutable pilot; no test-driven score tuning."""

from __future__ import annotations

import json

from .data import load_examples
from .io import digest, file_hash, read_jsonl, write_json, write_jsonl
from .models import adapter_identity
from .resources import resolve_models
from .runtime import create_run, environment
from .schema import Signal
from .verifiers.base import compatible_identity, score_examples, signal_identity
from .verifiers.units import sentences


def pilot_inputs(config, run):
    run = config.path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["kind"] != "pilot":
        raise ValueError("Expected a parent pilot run")
    lock = resolve_models(config)
    adapter = str(config.path(config.judge.adapter)) if config.judge.adapter else None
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
    state = json.loads((run / "pilot_state.json").read_text())
    baseline = config.path(state["judge_only_run"]) / "completion.json"
    if not json.loads(baseline.read_text()).get("complete"):
        raise ValueError("Finish J0 before computing pilot signal shards")
    return run, examples, lock


def score_pilot_parts(config, run, names, shard_index=0, num_shards=1):
    if not 0 <= shard_index < num_shards:
        raise ValueError("Invalid shard index/count")
    run, examples, lock = pilot_inputs(config, run)
    ensemble = config.conditions[config.evaluation.get("pilot_ensemble", "JE")]
    if not names or len(set(names)) != len(names) or set(names) - set(ensemble):
        raise ValueError("Select unique pilot-ensemble verifier names")
    subset = examples[shard_index::num_shards]
    if not subset:
        raise ValueError("Empty verifier shard")
    outputs = []
    for name in names:
        stem = run / "signal_parts" / f"{name}.{num_shards}.{shard_index}"
        target = stem.with_suffix(stem.suffix + ".jsonl")
        receipt = stem.with_suffix(stem.suffix + ".manifest.json")
        if receipt.exists():
            existing = json.loads(receipt.read_text())
            if (
                existing["sha256"] == file_hash(target)
                and existing["pilot_identity"] == json.loads((run / "manifest.json").read_text())["identity"]
                and existing["example_ids"] == [e.id for e in subset]
                and existing["verifier"] == name
                and existing["num_shards"] == num_shards
                and existing["shard_index"] == shard_index
            ):
                outputs.append(str(target))
                continue
            raise ValueError("Existing signal shard changed")
        # Each independent producer owns its SQLite file; no simultaneous NFS writers.
        worker_config = config.model_copy(update={"cache_path": str(stem) + ".sqlite"})
        scores, identities = score_examples(worker_config, subset, lock, [name])
        write_jsonl(
            target,
            [
                {
                    "example_id": e.id,
                    "input_hash": digest({"input": e.judge_input(), "sentences": sentences(e)}),
                    "signal": scores[e.id][name].model_dump(mode="json"),
                }
                for e in subset
            ],
        )
        write_json(
            receipt,
            {
                "pilot_identity": json.loads((run / "manifest.json").read_text())["identity"],
                "verifier": name,
                "num_shards": num_shards,
                "shard_index": shard_index,
                "example_ids": [e.id for e in subset],
                "sha256": file_hash(target),
                "identity": identities[name],
                "producer_environment": environment(),
            },
        )
        outputs.append(str(target))
    return outputs


def merge_pilot_parts(config, run, examples, lock, names):
    run = config.path(run)
    parent = json.loads((run / "manifest.json").read_text())["identity"]
    parts = sorted((run / "signal_parts").glob("*.manifest.json"))
    if not parts:
        raise ValueError("No pilot signal parts found")
    output = {e.id: {} for e in examples}
    by_id = {e.id: e for e in examples}
    identities, layouts, provenance = {}, {}, {}
    for path in parts:
        receipt = json.loads(path.read_text())
        name, count, index = receipt["verifier"], receipt["num_shards"], receipt["shard_index"]
        if name not in names or not 0 <= index < count or receipt["pilot_identity"] != parent:
            raise ValueError("Signal part does not belong to this pilot")
        layout = layouts.setdefault(name, {"count": count, "indices": set()})
        if layout["count"] != count or index in layout["indices"]:
            raise ValueError("Conflicting verifier shard layouts")
        layout["indices"].add(index)
        target = path.with_name(path.name.replace(".manifest.json", ".jsonl"))
        if file_hash(target) != receipt["sha256"]:
            raise ValueError("Signal shard checksum changed")
        saved = receipt["identity"]
        current = signal_identity(config, lock, name, saved.get("worker"))
        if not compatible_identity(
            saved, current, config.evaluation.get("allow_feature_hardware_transfer", False)
        ):
            raise ValueError("Signal producer configuration/code/software changed")
        if name in identities and not compatible_identity(saved, identities[name], True):
            raise ValueError("Verifier shards used different methods or software")
        identities.setdefault(name, saved)
        rows = read_jsonl(target)
        expected = [e.id for e in examples[index::count]]
        if receipt["example_ids"] != expected or [r["example_id"] for r in rows] != expected:
            raise ValueError("Signal shard does not contain its exact assigned examples")
        for row in rows:
            e = by_id[row["example_id"]]
            if row["input_hash"] != digest({"input": e.judge_input(), "sentences": sentences(e)}):
                raise ValueError("Signal shard input changed")
            signal = Signal.model_validate(row["signal"])
            if signal.name != name or (
                signal.status == "error" and not config.evaluation.get("allow_signal_errors", False)
            ):
                raise ValueError("Signal shard contains an invalid/error result")
            if name in output[e.id]:
                raise ValueError("Duplicate verifier/example result")
            output[e.id][name] = signal
        provenance[str(path.relative_to(run))] = {
            "receipt_sha256": file_hash(path),
            "data_sha256": receipt["sha256"],
            "producer_environment": receipt["producer_environment"],
        }
    if set(layouts) != set(names) or any(v["indices"] != set(range(v["count"])) for v in layouts.values()):
        raise ValueError("Missing verifier shards")
    if any(set(values) != set(names) for values in output.values()):
        raise ValueError("Incomplete pilot features")
    return output, identities, provenance
