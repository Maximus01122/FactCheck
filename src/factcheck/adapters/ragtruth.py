from __future__ import annotations

import json
from pathlib import Path

from ..schema import Evidence, Example, Gold, Label
from ._util import map_split_name, read_jsonl_file


def _serialize_source_info(source_info) -> str:
    if isinstance(source_info, str):
        return source_info.strip()
    if isinstance(source_info, dict):
        parts = []
        for key, value in source_info.items():
            if isinstance(value, str):
                parts.append(f"{key}: {value}")
            else:
                parts.append(f"{key}: {json.dumps(value, ensure_ascii=False)}")
        return "\n".join(parts).strip()
    return str(source_info).strip()


def _gold_label(response: dict) -> Label:
    quality = response.get("quality", "good")
    if quality == "incorrect_refusal":
        return "NOT ENOUGH INFO"
    labels = response.get("labels") or []
    active = [x for x in labels if not x.get("implicit_true")]
    if not active:
        return "SUPPORTS"
    contradiction_types = {
        "Evident Baseless Info",
        "Evident Conflict",
        "Subtle Baseless Info",
        "Subtle Conflict",
    }
    if any(x.get("label_type") in contradiction_types for x in active):
        return "REFUTES"
    return "REFUTES"


def load_ragtruth(
    data_dir: Path,
    *,
    task_types: tuple[str, ...] = ("QA", "Summary"),
    quality: str = "good",
    drop_implicit_only: bool = True,
) -> list[Example]:
    sources = {}
    source_path = data_dir / "source_info.jsonl"
    for row in read_jsonl_file(source_path):
        sources[row["source_id"]] = row

    examples: list[Example] = []
    for row in read_jsonl_file(data_dir / "response.jsonl"):
        if row.get("quality") != quality:
            continue
        src = sources.get(row["source_id"])
        if src is None:
            raise ValueError(f"RAGTruth missing source_id {row['source_id']}")
        if src.get("task_type") not in task_types:
            continue
        text = _serialize_source_info(src["source_info"])
        response = row["response"].strip()
        if not text or not response:
            continue
        split = map_split_name(row["split"])
        rid = row["id"]
        examples.append(
            Example(
                id=f"RAGTruth:{rid}",
                dataset="RAGTruth",
                source_id=f"RAGTruth:source:{row['source_id']}",
                group_id=f"RAGTruth:source:{row['source_id']}",
                split=split,
                claim=response,
                evidence=[Evidence(id="source", text=text)],
                gold=Gold(
                    label=_gold_label(row),
                    origin="RAGTruth response-level (hallucination spans; quality filter)",
                ),
                metadata={
                    "native_id": rid,
                    "source_id": row["source_id"],
                    "model": row.get("model"),
                    "task_type": src.get("task_type"),
                    "quality": row.get("quality"),
                    "span_count": len(row.get("labels") or []),
                    "drop_implicit_only": drop_implicit_only,
                },
            )
        )
    return examples