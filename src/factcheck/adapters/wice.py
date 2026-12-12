from __future__ import annotations

from pathlib import Path

from ..schema import Example, Gold
from ._util import join_evidence_blocks, map_split_name, read_jsonl_file

WICE_LABELS = {
    "supported": "SUPPORTS",
    "partially_supported": "NOT ENOUGH INFO",
    "not_supported": "REFUTES",
}


def _serialize_evidence(sentences: list[str]) -> list[Evidence]:
    return join_evidence_blocks([(f"ev_{i}", s) for i, s in enumerate(sentences)])


def wice_example(row: dict, *, split) -> Example:
    native = row["label"]
    if native not in WICE_LABELS:
        raise ValueError(f"Unknown WiCE label: {native!r}")
    meta = row.get("meta") or {}
    native_id = str(meta.get("id", ""))
    if not native_id:
        raise ValueError("WiCE row missing meta.id")
    claim = row["claim"].strip()
    evidence = _serialize_evidence(row["evidence"])
    if not claim or not evidence:
        raise ValueError(f"Empty WiCE claim or evidence: {native_id}")
    title = meta.get("claim_title", "")
    return Example(
        id=f"WiCE:{native_id}",
        dataset="WiCE",
        source_id=f"WiCE:{title}:{native_id}",
        group_id=f"WiCE:claim:{title}:{meta.get('claim_section', '')}",
        split=split,
        claim=claim,
        evidence=evidence,
        gold=Gold(label=WICE_LABELS[native], origin=f"WiCE entailment ({native})"),
        metadata={
            "native_id": native_id,
            "native_label": native,
            "claim_title": title,
            "claim_section": meta.get("claim_section"),
            "supporting_sentences": row.get("supporting_sentences"),
        },
    )


def load_wice(
    data_dir: Path,
    *,
    variant: str = "subclaim",
    splits: tuple[str, ...] = ("train", "dev", "test"),
) -> list[Example]:
    if variant not in {"subclaim", "claim"}:
        raise ValueError("WiCE variant must be subclaim or claim")
    examples: list[Example] = []
    for split_name in splits:
        candidates = [
            data_dir / f"{variant}_{split_name}.jsonl",
            data_dir / "entailment_retrieval" / variant / f"{variant}_{split_name}.jsonl",
            data_dir / "entailment_retrieval" / variant / f"{split_name}.jsonl",
        ]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"WiCE file not found for split {split_name}: {data_dir}")
        split = map_split_name("dev" if split_name == "dev" else split_name)
        for row in read_jsonl_file(path):
            examples.append(wice_example(row, split=split))
    return examples