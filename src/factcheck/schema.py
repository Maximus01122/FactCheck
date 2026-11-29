from __future__ import annotations

import math
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Split(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    DEVELOPMENT = "development"
    PILOT = "pilot_evaluation"
    TRANSFER = "external_transfer"
    TEST = "test"


Label = Literal["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")


class Evidence(Record):
    id: str
    text: str = Field(min_length=1)


class Gold(Record):
    label: Label
    origin: str


class Example(Record):
    id: str
    dataset: str
    source_id: str
    group_id: str
    split: Split
    question: str = ""
    claim: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)
    sentences: list[str] | None = None
    gold: Gold
    metadata: dict[str, Any] = Field(default_factory=dict)

    def judge_input(self) -> dict:
        # Deliberate allowlist: no gold, error explanations, stored evaluator results or arbitrary metadata.
        return {
            "claim": self.claim,
            "source": [x.model_dump() for x in self.evidence],
        }


class UnitSignal(Record):
    id: str
    text: str
    kind: str = "claim"
    score: float | None = None
    label: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class Signal(Record):
    name: str
    status: Literal["ok", "missing", "error"]
    score: float | None = None
    label: str | None = None
    units: list[UnitSignal] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    semantics: str
    reason: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    elapsed_seconds: float = 0.0

    @model_validator(mode="after")
    def no_fake_zero(self):
        if self.status != "ok" and (self.score is not None or self.label is not None or self.units):
            raise ValueError("Unavailable signals must have null scores/labels and no fabricated units")
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError("Scores must be finite")
        return self


class Judgment(Record):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    label: Label
    explanation: str | None
    evidence_ids: list[str]


class Prediction(Record):
    example_id: str
    dataset: str
    group_id: str
    split: Split
    condition: str
    input_hash: str
    prompt_hash: str
    status: Literal["ok", "error"]
    json_valid: bool = False
    schema_valid: bool = False
    gold: Gold
    prediction: Judgment | None = None
    raw_response: str | None = None
    signals: dict[str, Signal] = Field(default_factory=dict)
    error: str | None = None
    elapsed_seconds: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
