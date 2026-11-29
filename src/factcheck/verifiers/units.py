from __future__ import annotations

import re
from statistics import mean

from ..schema import Example, UnitSignal


def sentences(example: Example) -> list[str]:
    return example.sentences or [example.claim]


def windows(example: Example, words=120, overlap=30):
    if not 0 <= overlap < words:
        raise ValueError("Require 0 <= window_overlap < window_words")
    out = []
    for ev in example.evidence:
        spans = list(re.finditer(r"\S+", ev.text))
        for start in range(0, len(spans), words - overlap):
            stop = min(start + words, len(spans))
            out.append(
                {
                    "id": f"{ev.id}.w{start}",
                    "evidence_id": ev.id,
                    "text": ev.text[spans[start].start() : spans[stop - 1].end()],
                }
            )
            if stop == len(spans):
                break
    return out


def score_summary(units: list[UnitSignal], threshold: float | None = None):
    scores = sorted(x.score for x in units if x.score is not None)
    result = {"unit_count": len(units), "scored_units": len(scores)}
    if scores:
        result.update(
            mean=mean(scores), minimum=min(scores), lower_quantile_10=scores[int((len(scores) - 1) * 0.1)]
        )
        if threshold is not None:
            result.update(threshold=threshold, below_threshold=sum(x < threshold for x in scores))
    return result


def max_pair_units(claims, contexts, values, threshold=None):
    if len(values) != len(claims) * len(contexts):
        raise ValueError("Verifier did not return one result per sentence/evidence-window pair")
    units = []
    for i, claim in enumerate(claims):
        row = [float(x) for x in values[i * len(contexts) : (i + 1) * len(contexts)]]
        best = max(range(len(row)), key=row.__getitem__)
        units.append(
            UnitSignal(
                id=f"claim_{i}",
                text=claim,
                score=row[best],
                evidence_ids=[contexts[best]["evidence_id"]],
                label=None
                if threshold is None
                else ("supported" if row[best] >= threshold else "unsupported"),
                details={
                    "window_scores": [{"window_id": c["id"], "score": s} for c, s in zip(contexts, row)]
                },
            )
        )
    return units
