from __future__ import annotations

import random
from pathlib import Path

from ..schema import Evidence, Example, Gold, Split
from ._util import read_json


def _qa_rows(path: Path) -> list[dict]:
    data = read_json(path)
    if isinstance(data, list):
        return data
    raise ValueError(f"Expected JSON array in {path}")


def load_halueval(
    data_dir: Path,
    *,
    seed: int = 20261129,
    val_fraction: float = 0.1,
    include_summarization: bool = True,
) -> list[Example]:
    """HaluEval QA: knowledge as evidence; supported vs hallucinated answers as labels."""
    qa_path = data_dir / "qa_data.json"
    if not qa_path.is_file():
        qa_path = data_dir / "qa_samples.json"
    if not qa_path.is_file():
        raise FileNotFoundError(f"HaluEval QA file not found under {data_dir}")

    rows = _qa_rows(qa_path)
    examples: list[Example] = []
    for index, row in enumerate(rows):
        knowledge = (row.get("knowledge") or "").strip()
        if not knowledge:
            continue
        base_id = f"qa{index}"
        for field, label, origin in (
            ("right_answer", "SUPPORTS", "HaluEval QA non-hallucinated answer"),
            ("hallucinated_answer", "REFUTES", "HaluEval QA hallucinated answer"),
        ):
            answer = (row.get(field) or "").strip()
            if not answer:
                continue
            examples.append(
                Example(
                    id=f"HaluEval:{base_id}:{field}",
                    dataset="HaluEval",
                    source_id=f"HaluEval:qa:{index}",
                    group_id=f"HaluEval:qa:{index}",
                    split=Split.TRAIN,
                    claim=answer,
                    evidence=[Evidence(id="source", text=knowledge)],
                    gold=Gold(label=label, origin=origin),
                    metadata={
                        "native_id": base_id,
                        "field": field,
                        "question": row.get("question"),
                        "category": row.get("category"),
                    },
                )
            )

    if include_summarization:
        sum_path = data_dir / "summarization_data.json"
        if sum_path.is_file():
            for index, row in enumerate(_qa_rows(sum_path)):
                document = (row.get("document") or row.get("doc") or "").strip()
                summary = (row.get("summary") or "").strip()
                if not document or not summary:
                    continue
                halluc = row.get("hallucinated_summary") or row.get("hallucination_summary")
                if halluc:
                    for field, label in (("summary", "SUPPORTS"), ("hallucinated", "REFUTES")):
                        text = summary if field == "summary" else str(halluc).strip()
                        if not text:
                            continue
                        examples.append(
                            Example(
                                id=f"HaluEval:sum{index}:{field}",
                                dataset="HaluEval",
                                source_id=f"HaluEval:sum:{index}",
                                group_id=f"HaluEval:sum:{index}",
                                split=Split.TRAIN,
                                claim=text,
                                evidence=[Evidence(id="source", text=document)],
                                gold=Gold(
                                    label=label,
                                    origin="HaluEval summarization faithful vs hallucinated",
                                ),
                                metadata={"native_id": f"sum{index}", "field": field},
                            )
                        )

    if not examples:
        raise ValueError(f"No HaluEval examples parsed from {data_dir}")

    groups = sorted({e.group_id for e in examples})
    rng = random.Random(seed)
    rng.shuffle(groups)
    val_count = max(1, int(len(groups) * val_fraction))
    val_groups = set(groups[:val_count])
    out = []
    for e in examples:
        split = Split.VALIDATION if e.group_id in val_groups else Split.TRAIN
        out.append(e.model_copy(update={"split": split}))
    return out