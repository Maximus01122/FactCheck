"""Score frozen binary LLM-AggreFact Dev pairs without passing labels to the verifiers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil

from factcheck.config import load_config
from factcheck.io import file_hash, read_jsonl, write_json, write_jsonl
from factcheck.resources import resolve_models
from factcheck.runtime import code_identity
from factcheck.schema import Evidence
from factcheck.verifiers import score_examples


DEV_REVISION = "981dfd0bd8e58e7238a9ab92b2e6ea44bce918e4"
DEV_SHA256 = "656856b291aab6c898908286d18a9adecac87d9636ca1df3e6829f1f87bad84e"
DATASETS = ("ClaimVerify", "MeetingBank")
VERIFIERS = ("minicheck", "alignscore", "refchecker", "qafacteval", "entities", "similarity")


@dataclass(frozen=True)
class VerifierInput:
    id: str
    claim: str
    evidence: tuple[Evidence, ...]
    question: str = ""
    sentences: tuple[str, ...] | None = None

    def judge_input(self):
        return {"claim": self.claim, "source": [item.model_dump() for item in self.evidence]}


def load_dev(input_dir: Path):
    path = input_dir / "selection.jsonl"
    manifest = json.loads((input_dir / "manifest.json").read_text())
    source = manifest["input"]
    if (source["repo"], source["revision"], source["split"], source["filename"]) != (
        "lytang/LLM-AggreFact", DEV_REVISION, "dev", "data/dev-00000-of-00001.parquet"
    ) or manifest["test_accessed"] is not False:
        raise ValueError("Expected the pinned official Dev selection")
    if manifest["selection_sha256"] != DEV_SHA256 or file_hash(path) != DEV_SHA256:
        raise ValueError("Expected the frozen 500-pair selection")
    rows = read_jsonl(path)
    if len({row["id"] for row in rows}) != 500:
        raise ValueError("Expected 500 distinct Dev example IDs")
    return rows, file_hash(path)


def load_cohort(input_dir: Path, cohort: str):
    original, source_hash = load_dev(input_dir)
    if cohort == "dev":
        return original, source_hash
    probes = input_dir / "probes.jsonl"
    by_id = {row["id"]: row for row in original}
    result = []
    ids = set()
    for row in read_jsonl(probes):
        original_row = by_id[row["parent_id"]]
        if (row["id"] in ids or row["id"] in by_id or original_row["label"] != 1
                or row["label"] not in (0, 1) or not row["claim"].strip()
                or row["claim"] == original_row["claim"]):
            raise ValueError(f"Invalid probe: {row['id']}")
        ids.add(row["id"])
        result.append(original_row | row)
    if not result:
        raise ValueError("No probes to score")
    return result, file_hash(probes)


def score(args):
    rows, input_hash = load_cohort(args.input, args.cohort)
    if not 0 <= args.shard < args.shards:
        raise ValueError("Invalid shard index")
    rows = rows[args.shard::args.shards]
    names = args.verifier
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise ValueError("Submit scoring through Slurm")
    config = load_config(args.config)
    lock = resolve_models(config)
    root = Path(config.project_root)
    task_dir = args.run / "parts" / args.cohort / "+".join(names) / f"{args.shard:02d}-of-{args.shards:02d}"
    task_dir.mkdir(parents=True, exist_ok=True)
    identity = {
        "cohort": args.cohort,
        "input_sha256": input_hash,
        "config_sha256": config.fingerprint(),
        "script_sha256": file_hash(Path(__file__)),
        "names": names, "shard": args.shard, "shards": args.shards,
        "ids": [row["id"] for row in rows],
        "source_sha256": code_identity(root)["source_sha256"],
        "models": {key: value for key, value in lock.items() if key.split(".")[0] in names},
    }
    receipt_path = task_dir / "receipt.json"
    result_path = task_dir / "signals.jsonl"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        if receipt["identity"] != identity or receipt["sha256"] != file_hash(result_path):
            raise ValueError(f"Existing shard changed: {task_dir}")
        print(f"Verified completed shard {task_dir}")
        return
    if "refchecker" in names:
        destination = task_dir / "sources" / "refchecker_prompts.py"
        source_path = config.path(config.artifacts_dir) / "sources" / destination.name
        if not destination.exists() and source_path.is_file():
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(source_path, destination)
    config = config.model_copy(update={"artifacts_dir": str(task_dir), "cache_path": str(task_dir / "cache.sqlite")})
    inputs = [VerifierInput(row["id"], row["claim"], (Evidence(id="source", text=row["source"]),))
              for row in rows]
    signals, producers = score_examples(config, inputs, lock, names)
    results = [{"example_id": example.id, "signals": {key: value.model_dump(mode="json")
                for key, value in signals[example.id].items()}} for example in inputs]
    write_jsonl(result_path, results)
    write_json(receipt_path, {
        "identity": identity, "sha256": file_hash(result_path), "job_id": job_id,
        "producer": producers, "configuration": config.model_dump(mode="json"),
        "statuses": {name: {status: sum(row["signals"][name]["status"] == status for row in results)
                            for status in ("ok", "missing", "error")} for name in names},
    })
    print(f"Saved {len(results)} records in {result_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("operations/aggrefact_profile.yaml"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cohort", choices=("dev", "probe"), default="dev")
    parser.add_argument("--verifier", nargs="+", required=True, choices=VERIFIERS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    args.run = args.run.resolve()
    score(args)


if __name__ == "__main__":
    main()
