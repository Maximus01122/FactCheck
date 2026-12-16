from __future__ import annotations

import json

from .io import canonical
from .config import ScoreNormalization
from pydantic import ConfigDict
from typing import Literal

from .schema import Example, Judgment, Record, Signal


class BinaryJudgment(Record):
    """Two-label judge output ("SUPPORTED" / "NOT SUPPORTED"); stored internally as SUPPORTS / REFUTES.

    Lives here, not in schema.py: schema.py is hashed into the verifier feature identities, and
    changing it would mark all cached features as stale.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    label: Literal["SUPPORTED", "NOT SUPPORTED"]
    explanation: str | None
    evidence_ids: list[str]

    def to_judgment(self) -> Judgment:
        label = "SUPPORTS" if self.label == "SUPPORTED" else "REFUTES"
        return Judgment(label=label, explanation=self.explanation, evidence_ids=self.evidence_ids)


def normalized_score(score: float | None, normalization: ScoreNormalization | None = None):
    if score is None or normalization is None:
        return score
    scaled = (score - normalization.input_min) / (normalization.input_max - normalization.input_min)
    return min(1.0, max(0.0, scaled))


def normalization_details(signals: dict[str, Signal], normalizations: dict[str, ScoreNormalization]):
    details = {}
    for name, rule in normalizations.items():
        if name not in signals:
            continue
        raw = signals[name].score if signals[name].status == "ok" else None
        details[name] = {
            "raw_score": raw,
            "score": normalized_score(raw, rule),
            "clipped": raw is not None and not rule.input_min <= raw <= rule.input_max,
        }
    return details


def prompt_messages(
    template: str,
    example: Example,
    signals: dict[str, Signal],
    signal_scales: dict[str, str] | None = None,
    score_normalization: dict[str, ScoreNormalization] | None = None,
):
    # Deliberate allowlist: preserve rich raw signals on disk, expose final scores only.
    features = {}
    for name, signal in sorted(signals.items()):
        raw = signal.score if signal.status == "ok" else None
        rule = score_normalization.get(name) if score_normalization else None
        entry = {"score": normalized_score(raw, rule)}
        if signal_scales and name in signal_scales:
            entry["scale"] = signal_scales[name]
        features[name] = entry
    payload = example.judge_input()
    if features:
        payload["verifier_signals"] = features
    return [{"role": "system", "content": template}, {"role": "user", "content": canonical(payload)}]


def strict_json(raw: str):
    def no_duplicate_keys(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Duplicate JSON key: {key}")
            value[key] = item
        return value

    def no_constants(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    # No repair: fences, reasoning text, duplicate keys and NaN are format failures.
    return json.loads(raw, object_pairs_hook=no_duplicate_keys, parse_constant=no_constants)


def parse_judgment(raw: str, evidence_ids: set[str], label_mode: str = "three_class") -> Judgment:
    if label_mode == "binary_supported":
        result = BinaryJudgment.model_validate(strict_json(raw)).to_judgment()
    else:
        result = Judgment.model_validate(strict_json(raw))
    if set(result.evidence_ids) - evidence_ids:
        raise ValueError("Judge cited evidence IDs that were not supplied")
    return result


def target_completion(example: Example) -> str:
    # Human labels only; no invented human explanations or verifier-derived reference labels.
    return canonical(
        {
            "label": example.gold.label,
            "explanation": None,
            "evidence_ids": [],
        }
    )
