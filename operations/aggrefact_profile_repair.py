"""Recompute explicitly identified token overflows with smaller overlapping windows."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil

from factcheck.config import load_config
from factcheck.io import digest, file_hash, read_jsonl, write_json, write_jsonl
from factcheck.resources import resolve_models
from factcheck.schema import Evidence
from factcheck.verifiers import score_examples

from aggrefact_profile_score import VerifierInput, load_cohort


GPU_VERIFIERS = ("minicheck", "alignscore", "similarity", "refchecker")
OVERFLOW = {
    "minicheck": "MiniCheck pair exceeds token budget",
    "alignscore": "AlignScore input exceeds token limit",
    "similarity": "Similarity input exceeds token budget",
    "refchecker": "RefChecker NLI pair too long",
}
EXTRACTOR = "Triplet extraction reached token limit"
WINDOWS = ((60, 15), (30, 8), (15, 4), (7, 2))


def gather(run):
    all_inputs = {}
    original = {}
    ledgers = {}
    for cohort in ("dev", "probe"):
        rows, input_hash = load_cohort(run / "inputs", cohort)
        folder = run / "parts" / cohort / "+".join(GPU_VERIFIERS) / "00-of-01"
        backing = folder / "signals.jsonl"
        receipt = json.loads((folder / "receipt.json").read_text())
        data = read_jsonl(backing)
        if (receipt["sha256"] != file_hash(backing) or receipt["identity"]["input_sha256"] != input_hash
                or [row["id"] for row in rows] != [row["example_id"] for row in data]):
            raise ValueError(f"{cohort} GPU manifest changed")
        ledgers[cohort] = {"input": input_hash, "signal_file": receipt["sha256"]}
        for row, signal in zip(rows, data, strict=True):
            all_inputs[row["id"]] = (cohort, row)
            original[row["id"]] = signal["signals"]
    return all_inputs, original, ledgers


def repair(args):
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise ValueError("Submit through Slurm")
    all_inputs, original, ledgers = gather(args.run)
    records = []
    attempts = []
    unresolved = []
    config = load_config(args.config)
    lock = resolve_models(config)
    base_path = args.run / "token_budget_repair"
    receipt = base_path / "manifest.json"
    if receipt.is_file():
        state = json.loads(receipt.read_text())
        if state["original"] != ledgers or state["sha256"] != file_hash(base_path / "replacements.jsonl"):
            raise ValueError("Existing repair records changed")
        print("Verified completed token-budget repair")
        return
    for name in GPU_VERIFIERS:
        pending = {
            eid: signal for eid, scores in original.items()
            if (signal := scores[name])["status"] == "error" and (
                OVERFLOW[name] in (signal["reason"] or "") or
                (name == "refchecker" and EXTRACTOR in (signal["reason"] or "")))
        }
        extract_ids = {eid for eid, signal in pending.items() if EXTRACTOR in signal["reason"]}
        variants = [({"window_words": size, "window_overlap": overlap}, False) for size, overlap in WINDOWS]
        if extract_ids:
            variants = [({}, True), *variants]
        for number, (options, allow_more_tokens) in enumerate(variants, start=1):
            ids = [eid for eid in pending if allow_more_tokens == (eid in extract_ids)]
            if not ids:
                continue
            spec = config.verifiers[name]
            models = spec.models.copy()
            if allow_more_tokens:
                models["extractor"] = models["extractor"].model_copy(update={"max_new_tokens": 4096})
            spec = spec.model_copy(update={"options": spec.options | options, "models": models})
            task = base_path / name / f"attempt-{number:02d}"
            task.mkdir(parents=True, exist_ok=True)
            if name == "refchecker":
                current = task / "sources" / "refchecker_prompts.py"
                current.parent.mkdir(exist_ok=True)
                if not current.exists():
                    shutil.copyfile(config.path(config.artifacts_dir) / "sources" / current.name, current)
            modified = config.model_copy(update={
                "verifiers": config.verifiers | {name: spec},
                "artifacts_dir": str(task),
                "cache_path": str(task / "cache.sqlite"),
            })
            examples = [VerifierInput(eid, all_inputs[eid][1]["claim"],
                        (Evidence(id="source", text=all_inputs[eid][1]["source"]),)) for eid in ids]
            print(f"{name} retry {number} for {len(ids)} cases; options={options}; bigger extractor={allow_more_tokens}",
                  flush=True)
            returned, producer = score_examples(modified, examples, lock, [name])
            attempts.append({"verifier": name, "attempt": number, "options": options,
                             "extractor_max_new_tokens": models["extractor"].max_new_tokens
                             if name == "refchecker" else None,
                             "producer": producer[name], "ids": ids,
                             "statuses": dict(Counter(returned[eid][name].status for eid in ids))})
            for eid in ids:
                result = returned[eid][name]
                if result.status == "error":
                    continue
                records.append({
                    "cohort": all_inputs[eid][0], "example_id": eid, "name": name,
                    "original_error_sha256": digest(pending[eid]),
                    "original_error_reason": pending[eid]["reason"],
                    "attempt": number, "score": result.model_dump(mode="json"),
                })
                del pending[eid]
        unresolved.extend({"cohort": all_inputs[eid][0], "id": eid, "name": name,
                           "status": signal["status"], "reason": signal["reason"]}
                          for eid, signal in pending.items())
    path = base_path / "replacements.jsonl"
    write_jsonl(path, records)
    write_json(receipt, {
        "original": ledgers, "sha256": file_hash(path), "job_id": job_id,
        "script_sha256": file_hash(Path(__file__)), "attempts": attempts,
        "unresolved": unresolved, "replacement_count": len(records),
    })
    print(f"Recorded {len(records)} recovered results and {len(unresolved)} unresolved cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("operations/aggrefact_profile.yaml"))
    args = parser.parse_args()
    args.run = args.run.resolve()
    repair(args)


if __name__ == "__main__":
    main()
