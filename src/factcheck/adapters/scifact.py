from __future__ import annotations

from pathlib import Path

from ..schema import Evidence, Example, Gold
from ._util import join_evidence_blocks, map_split_name, read_json, read_jsonl_file

SCIFACT_VERDICT = {
    "SUPPORT": "SUPPORTS",
    "CONTRADICT": "REFUTES",
    "NOT_ENOUGH_INFO": "NOT ENOUGH INFO",
    "NOT ENOUGH INFO": "NOT ENOUGH INFO",
}


def _map_verdict(native: str) -> str:
    key = native.replace(" ", "_").upper()
    if key in SCIFACT_VERDICT:
        return SCIFACT_VERDICT[key]
    if native in SCIFACT_VERDICT.values():
        return native
    raise ValueError(f"Unknown SciFact verdict: {native!r}")


def _rationale_labels(evidence: dict) -> set[str]:
    labels: set[str] = set()
    for value in (evidence or {}).values():
        if isinstance(value, dict) and value.get("label"):
            labels.add(str(value["label"]))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and item.get("label"):
                    labels.add(str(item["label"]))
    return labels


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


def _claim_label(claim: dict) -> tuple[str, str]:
    if isinstance(claim.get("label"), str):
        return _map_verdict(claim["label"]), "SciFact claim verification"
    native = _rationale_labels(claim.get("evidence") or {})
    mapped = {_map_verdict(label) for label in native}
    if len(mapped) == 1:
        return next(iter(mapped)), "SciFact aggregated rationale labels"
    if len(mapped) > 1:
        return (
            "NOT ENOUGH INFO",
            "SciFact conflicting rationale labels across sentences",
        )
    return (
        "NOT ENOUGH INFO",
        "SciFact oracle abstract; no claim-level verdict in release row",
    )


def _has_oracle_evidence(claim: dict) -> bool:
    if claim.get("cited_doc_ids"):
        return True
    if claim.get("evidence"):
        return True
    return False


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
            if not _has_oracle_evidence(claim):
                continue
            evidence = _abstracts_for_claim(claim, corpus)
            if not evidence:
                continue
            text = claim["claim"].strip()
            if not text:
                continue
            label, origin = _claim_label(claim)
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
                    gold=Gold(label=label, origin=origin),
                    metadata={
                        "native_id": cid,
                        "cited_doc_ids": claim.get("cited_doc_ids"),
                        "original_split": split_name,
                        "rationale_labels": sorted(_rationale_labels(claim.get("evidence") or {})),
                    },
                )
            )
    return examples