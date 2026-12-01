"""Prepare the verifier selection sample from the pinned LLM-AggreFact Dev release."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import unicodedata

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import GatedRepoError
import pyarrow.parquet as pq


DEV_REPO = "lytang/LLM-AggreFact"
DEV_REVISION = "981dfd0bd8e58e7238a9ab92b2e6ea44bce918e4"
DEV_FILE = "data/dev-00000-of-00001.parquet"
MINICHECK_REPO = "lytang/C2D-and-D2C-MiniCheck"
MINICHECK_REVISION = "1f698000d2f0e39c6830c74d66f793c02a1d9259"
MINICHECK_FILES = {
    "C2D": ("data/c2d-00000-of-00001-5a473df7966a0bbe.parquet",
            "b554efbf2cbd7b5811e29c320a8587d67f076390dbc0c5726bf3501f37ae9e0b"),
    "D2C": ("data/d2c-00000-of-00001-fb38b2c3dc66f609.parquet",
            "389b1694864862a574157b8c96be82931c99571c36de61b55cee53839742b9e5"),
}
DATASETS = {"ClaimVerify": "ClaimVerify", "TofuEval-MeetB": "MeetingBank"}
SEED = 20261129
TARGET = 250
TOLERANCE = 25


def sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def text_id(value: str) -> str:
    normalized = normalize(value)
    if not normalized:
        raise ValueError("Empty normalized claim or source")
    return sha(normalized)


@dataclass(frozen=True)
class Pair:
    claim: str
    source: str

    @classmethod
    def from_text(cls, claim: str, source: str):
        return cls(text_id(claim), text_id(source))


@dataclass
class ReferenceIndex:
    pairs: set[Pair]
    claims: set[str]
    sources: set[str]

    @classmethod
    def build(cls, pairs):
        unique = set(pairs)
        return cls(unique, {pair.claim for pair in unique}, {pair.source for pair in unique})

    def add_counts(self, pair: Pair, counts: Counter):
        counts["pair"] += pair in self.pairs
        counts["claim"] += pair.claim in self.claims
        counts["source"] += pair.source in self.sources


def read_parquet(path: Path, columns: list[str]):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        yield from batch.to_pylist()


def local_reference(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            yield Pair.from_text(row["claim"], "\n".join(part["text"] for part in row["evidence"]))


def references(root: Path):
    result = {}
    locations = {
        "VitaminC_pilot": root / "artifacts/data/pilot_evaluation.jsonl",
        "VitaminC_readiness": root / "artifacts/readiness_cluster/examples.jsonl",
    }
    if not locations["VitaminC_readiness"].is_file():
        locations["VitaminC_readiness"] = root / "artifacts/readiness/examples.jsonl"
    for name, path in locations.items():
        pairs = list(local_reference(path))
        expected = 1000 if name == "VitaminC_pilot" else 10
        if len(pairs) != expected:
            raise ValueError(f"{name}: expected {expected} prepared rows, found {len(pairs)}")
        result[name] = (
            ReferenceIndex.build(pairs),
            {"path": str(path.relative_to(root)), "sha256": file_sha(path), "rows": len(pairs)},
        )
    for name, (filename, expected_sha) in MINICHECK_FILES.items():
        path = download(MINICHECK_REPO, MINICHECK_REVISION, filename)
        if file_sha(path) != expected_sha:
            raise ValueError(f"MiniCheck {name}: unexpected file checksum")
        pairs = [Pair.from_text(row["claim"], row["doc"]) for row in read_parquet(path, ["claim", "doc"])]
        result[f"MiniCheck_{name}"] = (
            ReferenceIndex.build(pairs),
            {"repo": MINICHECK_REPO, "revision": MINICHECK_REVISION, "path": filename,
             "sha256": expected_sha, "rows": len(pairs)},
        )
    return result


def download(repo: str, revision: str, filename: str) -> Path:
    return Path(hf_hub_download(repo, filename=filename, repo_type="dataset", revision=revision))


def choose_groups(groups: dict, dataset: str) -> list:
    ordered = sorted(groups, key=lambda group: sha(f"{SEED}:{dataset}:{group}"))
    # Subset sum with a two-bit label mask, so both classes remain measurable.
    solutions = {(0, 0): ()}
    for group in ordered:
        rows = groups[group]
        label_mask = sum(1 << label for label in {row["label"] for row in rows})
        for (size, mask), chosen in list(solutions.items()):
            new_size = size + len(rows)
            if new_size <= TARGET + TOLERANCE:
                solutions.setdefault((new_size, mask | label_mask), (*chosen, group))
    feasible = [size for size, mask in solutions if mask == 3 and abs(size - TARGET) <= TOLERANCE]
    if not feasible:
        raise ValueError(f"{dataset}: no whole-source sample within {TARGET} ± {TOLERANCE} with both labels")
    size = min(feasible, key=lambda size: (abs(size - TARGET), size))
    return solutions[(size, 3)]


def select(dev: Path, ref: dict):
    seen_names = Counter()
    source_datasets = defaultdict(set)
    claim_datasets = defaultdict(set)
    candidates = defaultdict(list)
    columns = ["dataset", "doc", "claim", "label", "contamination_identifier"]
    for index, row in enumerate(read_parquet(dev, columns)):
        seen_names[row["dataset"]] += 1
        dataset = DATASETS.get(row["dataset"])
        if dataset is None:
            continue
        if type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError(f"Unexpected binary label at Dev row {index}")
        pair = Pair.from_text(row["claim"], row["doc"])
        source_datasets[pair.source].add(dataset)
        claim_datasets[pair.claim].add(dataset)
        candidates[dataset].append((pair, {
            "id": f"aggrefact-dev-{index}",
            "dev_row": index,
            "dataset": dataset,
            "original_dataset": row["dataset"],
            "claim": row["claim"],
            "source": row["doc"],
            "label": row["label"],
            "source_group": pair.source,
            "contamination_identifier": row["contamination_identifier"],
        }))

    missing = set(DATASETS.values()) - candidates.keys()
    if missing:
        raise ValueError(f"Missing target datasets {sorted(missing)}; available names: {dict(seen_names)}")
    selected = []
    summaries = {}
    for dataset, entries in candidates.items():
        hit_counts = {name: Counter(pair=0, claim=0, source=0) for name in ref}
        shared_sources = {pair.source for pair, _ in entries if len(source_datasets[pair.source]) > 1}
        shared_claims = {pair.claim for pair, _ in entries if len(claim_datasets[pair.claim]) > 1}
        blocked_groups = {pair.source for pair, _ in entries
                          if pair.source in shared_sources or pair.claim in shared_claims}
        pair_labels = defaultdict(set)
        for pair, row in entries:
            pair_labels[pair].add(row["label"])
            for name, (ref_index, _) in ref.items():
                ref_index.add_counts(pair, hit_counts[name])
                if pair.claim in ref_index.claims or pair.source in ref_index.sources:
                    blocked_groups.add(pair.source)

        conflicting_pairs = {pair for pair, labels in pair_labels.items() if len(labels) > 1}
        blocked_groups.update(pair.source for pair in conflicting_pairs)
        groups = defaultdict(list)
        eligible_pairs = set()
        duplicates = 0
        for pair, row in entries:
            if pair.source in blocked_groups:
                continue
            if pair in eligible_pairs:
                duplicates += 1
                continue
            eligible_pairs.add(pair)
            groups[pair.source].append(row)

        chosen = choose_groups(groups, dataset)
        rows = [row for group in chosen for row in groups[group]]
        for row in rows:
            pair = Pair.from_text(row["claim"], row["source"])
            if any(pair.claim in index.claims or pair.source in index.sources for index, _ in ref.values()):
                raise ValueError(f"Reference overlap after selection for {row['id']}")
        summaries[dataset] = {
            "candidate_rows": len(entries),
            "candidate_labels": dict(Counter(row["label"] for _, row in entries)),
            "candidate_groups": len({pair.source for pair, _ in entries}),
            "candidate_reference_hits": hit_counts,
            "shared_sources_between_targets": len(shared_sources),
            "shared_claims_between_targets": len(shared_claims),
            "conflicting_duplicate_pairs": len(conflicting_pairs),
            "excluded_groups": len(blocked_groups),
            "excluded_rows": sum(pair.source in blocked_groups for pair, _ in entries),
            "deduplicated_rows": duplicates,
            "eligible_rows": len(eligible_pairs),
            "eligible_labels": dict(Counter(row["label"] for group in groups.values() for row in group)),
            "eligible_groups": len(groups),
            "selected_rows": len(rows),
            "selected_labels": dict(Counter(row["label"] for row in rows)),
            "selected_groups": len(chosen),
        }
        selected.extend(rows)

    if len({row["source_group"] for row in selected}) != sum(
        summary["selected_groups"] for summary in summaries.values()
    ):
        raise ValueError("A source group spans both selected datasets")
    return sorted(selected, key=lambda row: row["dev_row"]), summaries, seen_names


def write_output(output: Path, rows: list, manifest: dict):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "selection"
        staged.mkdir(mode=0o700)
        data = staged / "selection.jsonl"
        with data.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        manifest["selection_sha256"] = file_sha(data)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8")
        if output.exists():
            current = output / "manifest.json"
            if (not current.is_file() or current.read_bytes() != (staged / current.name).read_bytes()
                    or not (output / data.name).is_file()
                    or file_sha(output / data.name) != manifest["selection_sha256"]):
                raise FileExistsError(f"Different or incomplete selection exists at {output}")
            return
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output", type=Path, default=root / "artifacts/aggrefact_selection")
    args = parser.parse_args()
    try:
        dev = download(DEV_REPO, DEV_REVISION, DEV_FILE)
    except GatedRepoError:
        parser.exit(1, "LLM-AggreFact Dev is gated. Accept access on the official dataset page, "
                       "then use hf auth login. No selection was written.\n")
    ref = references(root)
    rows, summaries, names = select(dev, ref)
    manifest = {
        "input": {"repo": DEV_REPO, "revision": DEV_REVISION, "filename": DEV_FILE,
                  "split": "dev", "sha256": file_sha(dev), "dataset_counts": dict(names)},
        "seed": SEED,
        "target_per_dataset": TARGET,
        "tolerance_per_dataset": TOLERANCE,
        "source_group": "sha256(NFKC + casefold + whitespace collapse on full source)",
        "selection_rule": "seeded source-group order; nearest whole-group count with both labels",
        "reference_match": "exact normalized claim/source/pair; exclude entire matching source groups",
        "test_accessed": False,
        "references": {name: info for name, (_, info) in ref.items()},
        "datasets": summaries,
        "script_sha256": file_sha(Path(__file__)),
    }
    write_output(args.output, rows, manifest)
    for name, result in summaries.items():
        print(f"{name}: {result['selected_rows']} pairs from {result['selected_groups']} source groups"
              f" (labels: {result['selected_labels']})")
    print(f"Manifest: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
