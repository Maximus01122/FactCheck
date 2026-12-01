"""Compare a frozen Judge with and without saved scores on the binary AggreFact Dev selection."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import fcntl
import json
import math
import os
from pathlib import Path
import resource
from statistics import median, quantiles
from time import perf_counter
from typing import Literal

from pydantic import ConfigDict

from aggrefact_profile_score import DATASETS, DEV_REVISION, VERIFIERS, VerifierInput, load_dev
from factcheck.config import load_config
from factcheck.io import digest, file_hash, read_jsonl, write_json, write_jsonl
from factcheck.metrics import metrics
from factcheck.models import HFJudge
from factcheck.prompts import normalized_score, prompt_messages, strict_json
from factcheck.runtime import Store, code_identity, environment, seed_all
from factcheck.schema import Evidence, Record, Signal


LABELS = ("NOT SUPPORTED", "SUPPORTS")
CONDITIONS = ("J0", "JE")
SCORES_SHA256 = "0531f327ed9f61ba09c5d4f5b7d707feab536790895d21ee48cf5ace56726ac0"


class BinaryJudgment(Record):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    label: Literal["NOT SUPPORTED", "SUPPORTS"]
    explanation: str | None
    evidence_ids: list[Literal["source"]]


def load_inputs(profile):
    rows, selection_hash = load_dev(profile / "inputs")
    score_path = profile / "cpu_window_retry" / "analysis" / "dev_predictions.jsonl"
    if file_hash(score_path) != SCORES_SHA256:
        raise ValueError("Expected the final frozen profiling scores")
    scored = read_jsonl(score_path)
    by_id = {row["id"]: row for row in scored}
    if (len(scored) != len(rows) or by_id.keys() != {row["id"] for row in rows}
            or Counter(row["dataset"] for row in rows) != {dataset: 250 for dataset in DATASETS}):
        raise ValueError("ClaimVerify and MeetingBank must have 250 matching examples each")
    for row in rows:
        saved = by_id[row["id"]]
        metadata = ("dataset", "source_group", "label")
        if any(row[k] != saved[k] for k in metadata) or row["label"] not in (0, 1):
            raise ValueError(f"Mismatch between selection and scores for {row['id']}")
        signals = {}
        for name in VERIFIERS:
            score = saved["scores"][name]
            if score is not None and not math.isfinite(score):
                raise ValueError(f"Nonfinite {name} score for {row['id']}")
            signals[name] = Signal(name=name, score=score, status=saved["status"][name], semantics="")
        row["signals"] = signals
    return rows, selection_hash


def sample_pairs(rows, n_per_dataset):
    """Cover document lengths and avoid repeating source groups where possible."""
    if n_per_dataset is None:
        return rows
    if not 1 <= n_per_dataset <= 250:
        raise ValueError("Expected between 1 and 250 pairs per dataset")
    selected = []
    for dataset in DATASETS:
        part = sorted((row for row in rows if row["dataset"] == dataset),
                      key=lambda row: (len(row["source"].split()), row["id"]))
        available = set(range(len(part)))
        groups = set()
        for i in range(n_per_dataset):
            target = (2 * i + 1) * len(part) // (2 * n_per_dataset)
            index = min(available, key=lambda j: (part[j]["source_group"] in groups, abs(j - target), j))
            available.remove(index)
            group = part[index]["source_group"]
            groups.add(group)
            selected.append(part[index])
    return selected


def prepare_weights(spec):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    def complete(path):
        index = path / "model.safetensors.index.json"
        if index.is_file():
            index_data = json.loads(index.read_text())
            shards = set(index_data["weight_map"].values())
            weights = bool(shards) and all((path / shard).is_file() for shard in shards)
        else:
            weights = (path / "model.safetensors").is_file()
        return weights and (path / "tokenizer.json").is_file() and (path / "config.json").is_file()

    if len(spec.revision) != 40 or any(c not in "0123456789abcdef" for c in spec.revision):
        raise ValueError("Expected a pinned Hugging Face model revision")
    try:
        cached = Path(snapshot_download(spec.id, revision=spec.revision, local_files_only=True))
        if complete(cached):
            print(f"Using cached {spec.id} at {spec.revision}")
            return
    except LocalEntryNotFoundError:
        pass
    print(f"Downloading {spec.id} at {spec.revision}", flush=True)
    downloaded = Path(snapshot_download(
        spec.id, revision=spec.revision, max_workers=3,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model"],
    ))
    if not complete(downloaded):
        raise RuntimeError(f"Missing model shards or tokenizer at {downloaded}")


def inputs_for(row, condition, template, config):
    example = VerifierInput(row["id"], row["claim"], (Evidence(id="source", text=row["source"]),))
    signals = row["signals"] if condition == "JE" else {}
    return prompt_messages(
        template, example, signals, config.prompt_signal_scales, config.prompt_score_normalization
    ), signals


def evaluate_case(judge, row, condition, template, config):
    import torch

    messages, signals = inputs_for(row, condition, template, config)
    on_cuda = judge.model.device.type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    generation = {}
    parsed = result = None
    json_valid = schema_valid = False
    error = None
    try:
        generation = judge.generate(messages)
        parsed = strict_json(generation["text"])
        json_valid = True
        result = BinaryJudgment.model_validate(parsed)
        schema_valid = True
        if generation["truncated"]:
            raise ValueError("Output reached max_new_tokens without EOS")
    except (ValueError, RuntimeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {
        "example_id": row["id"], "condition": condition, "dataset": row["dataset"],
        "group_id": row["source_group"], "gold": {"label": LABELS[row["label"]]},
        "prediction": result if error is None else None,
        "raw_response": generation.get("text"), "status": "error" if error else "ok",
        "error": error, "json_valid": json_valid, "schema_valid": schema_valid,
        "truncated": generation.get("truncated"),
        "input_tokens": generation.get("input_tokens"), "output_tokens": generation.get("output_tokens"),
        "elapsed_seconds": perf_counter() - start, "prompt_hash": digest(messages),
        "signals": {name: signal.model_dump(mode="json") for name, signal in signals.items()},
        "prompt_scores": {name: normalized_score(signal.score, config.prompt_score_normalization.get(name))
                          for name, signal in signals.items()},
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if on_cuda else None,
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved() if on_cuda else None,
        "job_id": os.environ["SLURM_JOB_ID"],
    }, generation.get("generation_config")


def summarize(predictions):
    def stats(rows):
        result = metrics(rows, labels=LABELS)
        if rows:
            times = [row["elapsed_seconds"] for row in rows]
            result |= {
                "median_judge_seconds": median(times),
                "p95_judge_seconds": quantiles(times, n=100, method="inclusive")[94] if len(times) >= 2 else times[0],
                "sum_judge_seconds": sum(times),
                "truncated": sum(row["truncated"] is True for row in rows),
            }
            for field in ("gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes"):
                result[field] = max((row[field] for row in rows if row[field] is not None), default=None)
        return result

    def correct(row):
        return row["status"] == "ok" and row["prediction"]["label"] == row["gold"]["label"]

    sections = {}
    for dataset in (*DATASETS, "all"):
        rows = [row for row in predictions if dataset == "all" or row["dataset"] == dataset]
        left, right = ({r["example_id"]: r for r in rows if r["condition"] == c} for c in CONDITIONS)
        paired = Counter((correct(left[i]), correct(right[i])) for i in left.keys() & right.keys())
        sections[dataset] = {
            "J0": stats(list(left.values())), "JE": stats(list(right.values())),
            "paired_correctness": {"both_correct": paired[True, True], "only_J0": paired[True, False],
                                   "only_JE": paired[False, True], "both_wrong": paired[False, False]},
        }
    return sections


def run(args):
    import torch

    job_id = os.environ["SLURM_JOB_ID"]
    config = load_config(args.config)
    rows, selection_hash = load_inputs(args.profile)
    rows = sample_pairs(rows, config.evaluation.get("aggrefact_pairs_per_dataset"))
    template = config.path(config.prompt).read_text(encoding="utf-8")
    code = code_identity(Path(config.project_root))
    env = environment()
    identity = {
        "config": config.model_dump(mode="json"), "prompt": template, "conditions": CONDITIONS,
        "split": "dev", "data_revision": DEV_REVISION, "selection_sha256": selection_hash,
        "selected_example_ids": [row["id"] for row in rows],
        "scores_sha256": SCORES_SHA256, "code_commit": code["git_commit"], "code": code["source_sha256"],
        "runner_sha256": file_hash(__file__), "packages": env["packages"],
        "import_bundle_sha256": env["import_bundle_sha256"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock, closing(Store(args.out / "predictions.sqlite")) as store:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.out, store, job_id, config, template, rows, identity, code, env)


def execute(out, store, job_id, config, template, rows, identity, code, env):
    import torch

    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["identity_sha256"] != digest(identity):
            raise ValueError("Resume rejected due to changed inputs, configuration, code or packages")
    else:
        write_json(manifest, {"identity_sha256": digest(identity), "identity": identity, "code": code})
        write_json(out / "judgment_schema.json", BinaryJudgment.model_json_schema())
    start = perf_counter()
    attempt = {"job_id": job_id, "environment": env, "model_load_seconds": None}
    judge = None
    try:
        if len(store.values()) == 2 * len(rows):
            return
        seed_all(config.seed, config.deterministic_algorithms)
        if config.judge.device == "cuda":
            attempt["gpu_total_bytes"] = torch.cuda.get_device_properties(0).total_memory
        if config.judge.device == "cpu":
            attempt["cpu_threads"] = torch.get_num_threads()
            with Path("/proc/cpuinfo").open() as cpuinfo:
                attempt["cpu_model"] = next((line.partition(":")[2].strip() for line in cpuinfo
                                             if line.startswith("model name")), None)
            print(f"CPU: {attempt['cpu_model']} with {attempt['cpu_threads']} PyTorch threads", flush=True)
        download_start = perf_counter()
        prepare_weights(config.judge)
        attempt["weight_preparation_seconds"] = perf_counter() - download_start
        load_start = perf_counter()
        judge = HFJudge(config.judge)
        attempt["model_load_seconds"] = perf_counter() - load_start
        attempt["model_device"] = str(judge.model.device)
        if judge.model.device.type == "cuda":
            attempt["model_load_gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        write_json(out / "attempts" / f"{job_id}.json", attempt)
        generation_file = out / "generation_config.json"
        for i, row in enumerate(rows):
            # Alternate which condition goes first to distribute order and warm-up effects.
            for condition in (CONDITIONS if i % 2 == 0 else reversed(CONDITIONS)):
                key = digest([row["id"], condition])
                if store.get(key) is not None:
                    continue
                prediction, generation_config = evaluate_case(judge, row, condition, template, config)
                store.put(key, prediction)
                if generation_config and not generation_file.exists():
                    write_json(generation_file, generation_config)
            if len(rows) <= 25 or (i + 1) % 25 == 0:
                print(f"Completed both conditions through pair {i + 1}/{len(rows)}", flush=True)
    finally:
        if judge:
            judge.close()
        attempt["wall_seconds"] = perf_counter() - start
        attempt["host_peak_rss_linux_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(out / "attempts" / f"{job_id}.json", attempt)
        predictions = store.values()
        write_jsonl(out / "predictions.jsonl", predictions)
        write_json(out / "metrics.json", summarize(predictions))
        write_json(out / "completion.json", {"expected": 2 * len(rows), "stored": len(predictions),
                                              "complete": len(predictions) == 2 * len(rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("operations/aggrefact_judge.yaml"))
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
