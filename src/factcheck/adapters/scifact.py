from __future__ import annotations

from pathlib import Path

from ..schema import Evidence, Example, Gold
from ._util import join_evidence_blocks, map_split_name, read_json, read_jsonl_file

SCIFACT_VERDICT = {
    "SUPPORT": "SUPPORTS",
    "CONTRADICT": "REFUTES",
    "NOT_ENOUGH_INFO": "NOT ENOUGH INFO",
}


def _abstracts_for_claim(claim: dict, corpus: dict[str, dict]) -> list[Evidence]:
    cited = claim.get("cited_doc_ids") or []
    if not cited and claim.get("evidence"):
        cited = [int(k) for k in claim["evidence"].keys()]
    blocks = []
    for doc_id in cited:
        doc = corpus.get(int(doc_id)) or corpus.get(str(doc_id))
        if not doc:
            continue
        raw = doc.get("abstract") or ""
        if isinstance(raw, list):
            abstract = " ".join(str(s).strip() for s in raw if str(s).strip())
        else:
            abstract = str(raw).strip()
        if abstract:
            blocks.append((f"doc_{doc_id}", abstract))
    return join_evidence_blocks(blocks)


def _claim_label(claim: dict) -> str:
    if "label" in claim and isinstance(claim["label"], str):
        key = claim["label"].replace(" ", "_").upper()
        if key in SCIFACT_VERDICT:
            return SCIFACT_VERDICT[key]
        if claim["label"] in SCIFACT_VERDICT.values():
            return claim["label"]
    evidence = claim.get("evidence") or {}
    labels = {v.get("label") for v in evidence.values() if isinstance(v, dict) and v.get("label")}
    labels.discard(None)
    if len(labels) == 1:
        return SCIFACT_VERDICT[next(iter(labels))]
    if not evidence:
        return "NOT ENOUGH INFO"
    raise ValueError(f"Ambiguous SciFact labels for claim id={claim.get('id')}: {labels}")


def load_scifact(
    data_dir: Path,
    *,
    splits: tuple[str, ...] = ("train", "dev"),
) -> list[Example]:
    corpus = {}
    for row in read_jsonl_file(data_dir / "corpus.jsonl"):
        corpus[row["doc_id"]] = row

    examples: list[Example] = []
    for split_name in splits:
        json_path = data_dir / f"claims_{split_name}.json"
        jsonl_path = data_dir / f"claims_{split_name}.jsonl"
        if json_path.is_file():
            claims = read_json(json_path)
        elif jsonl_path.is_file():
            claims = read_jsonl_file(jsonl_path)
        else:
            raise FileNotFoundError(f"SciFact claims file not found for split {split_name}: {data_dir}")
        split = map_split_name("dev" if split_name == "dev" else split_name)
        for claim in claims:
            if "label" not in claim and not claim.get("evidence"):
                continue
            evidence = _abstracts_for_claim(claim, corpus)
            if not evidence:
                continue
            text = claim["claim"].strip()
            if not text:
                continue
            try:
                label = _claim_label(claim)
            except ValueError:
                continue
            cid = claim["id"]
            examples.append(
                Example(
                    id=f"SciFact:{cid}",
                    dataset="SciFact",
                    source_id=f"SciFact:claim:{cid}",
                    group_id=f"SciFact:claim:{cid}",
                    split=split,
                    claim=text,
                    evidence=evidence,
                    gold=Gold(label=label, origin="SciFact claim verification"),
                    metadata={
                        "native_id": cid,
                        "cited_doc_ids": claim.get("cited_doc_ids"),
                        "original_split": split_name,
                    },
                )
            )
    return examples