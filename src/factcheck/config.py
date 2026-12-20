from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from .io import digest, file_hash
from .schema import Record


class ModelSpec(Record):
    id: str
    revision: str = "main"
    device: str = "auto"
    dtype: str = "auto"
    adapter: str | None = None
    load_in_4bit: bool = False
    attention_implementation: str = "sdpa"
    max_input_tokens: int = Field(default=24576, gt=0)
    max_new_tokens: int = Field(default=384, gt=0)
    enable_thinking: bool = False
    do_sample: bool = False
    temperature: float = Field(default=0.7, gt=0)
    top_p: float = Field(default=0.9, gt=0, le=1)


class InferenceSpec(Record):
    """How the judge is run. "hf" = in-process transformers (one example at a time); "vllm" = a running
    vLLM OpenAI-compatible server (scripts/vllm_serve.sh), called concurrently so the server can batch.

    Deliberately not part of ModelSpec: ModelSpec is dumped into the verifier signal identities, and
    changing it would mark all cached features as stale."""

    backend: Literal["hf", "vllm"] = "hf"
    base_url: str = "http://127.0.0.1:8000/v1"
    served_model_name: str | None = None  # default: judge.id (or "judge" when a LoRA adapter is served)
    concurrency: int = Field(default=64, gt=0)  # requests in flight; the server batches them
    request_timeout_seconds: float = Field(default=600.0, gt=0)
    retries: int = Field(default=2, ge=0)
    guided_json: bool = False  # constrain output to the judgment JSON schema (always valid, no free reasoning)
    explanation_max_chars: int | None = Field(default=240, gt=0)  # only used with guided_json
    api_key: str | None = None


class VerifierSpec(Record):
    backend: str
    enabled: bool = True
    models: dict[str, ModelSpec] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)


class TrainingSpec(Record):
    method: str = "sft"
    condition: str = "M4"
    max_length: int = Field(default=24576, gt=0)
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    num_train_epochs: float = 1.0
    max_steps: int = -1
    save_steps: int = 100
    eval_steps: int = 100
    logging_steps: int = 10
    save_total_limit: int = 3
    gradient_checkpointing: bool = True
    lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: list[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    beta: float = Field(default=0.1, gt=0)
    preference_strategy: str = "from_predictions"
    preference_predictions: list[str] = Field(default_factory=list)
    resume_from_checkpoint: str | None = None
    overflow_policy: str = "error"
    extra_arguments: dict[str, Any] = Field(default_factory=dict)


class ScoreNormalization(Record):
    input_min: float
    input_max: float

    @model_validator(mode="after")
    def increasing_range(self):
        if self.input_max <= self.input_min:
            raise ValueError("Score normalization requires input_max > input_min")
        return self


class SupportDecisionRule(Record):
    threshold: float = Field(ge=0, le=1)
    uncertainty_margin: float = Field(default=0.0, ge=0, le=0.5)
    origin: str = Field(min_length=1)

    @model_validator(mode="after")
    def bounded_band(self):
        if not self.uncertainty_margin <= self.threshold <= 1 - self.uncertainty_margin:
            raise ValueError("Uncertainty band must remain inside the raw 0-1 support scale")
        return self


class ConflictAnalysisSpec(Record):
    enabled: bool = False
    support_rules: dict[str, SupportDecisionRule] = Field(default_factory=dict)
    review_random: int = Field(default=50, ge=0)
    review_conflict: int = Field(default=50, ge=0)

    @model_validator(mode="after")
    def enough_rules(self):
        if self.enabled and len(self.support_rules) < 2:
            raise ValueError("Conflict analysis requires at least two explicit support rules")
        return self


class Experiment(Record):
    name: str = "experiment"
    seed: int = 20261129
    generation_seed: int | None = None
    project_root: str = "."
    artifacts_dir: str = "artifacts"
    runs_dir: str = "runs"
    cache_path: str = ".cache/signals.sqlite"
    model_lock: str = "configs/models.lock.json"
    condition_prompts: dict[str, str] = Field(default_factory=dict)
    prompt_reason: str = "Per-condition system templates (M0–M6 experimental ladder)."
    prompt_signal_scales: dict[str, str] = Field(default_factory=dict)
    prompt_score_normalization: dict[str, ScoreNormalization] = Field(default_factory=dict)
    judge: ModelSpec
    inference: InferenceSpec = Field(default_factory=InferenceSpec)
    # "binary_supported": the judge answers "SUPPORTED" / "NOT SUPPORTED"; stored as SUPPORTS / REFUTES.
    label_mode: Literal["three_class", "binary_supported"] = "three_class"
    verifiers: dict[str, VerifierSpec] = Field(default_factory=dict)
    conditions: dict[str, list[str]] = Field(default_factory=dict)
    data: dict[str, Any] = Field(default_factory=dict)
    training: TrainingSpec = Field(default_factory=TrainingSpec)
    evaluation: dict[str, Any] = Field(default_factory=dict)
    conflict_analysis: ConflictAnalysisSpec = Field(default_factory=ConflictAnalysisSpec)
    verifier_skip_datasets: dict[str, list[str]] = Field(default_factory=dict)
    deterministic_algorithms: bool = False
    bootstrap_samples: int = 2000
    loaded_configs: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def known_verifiers(self):
        for name in self.conflict_analysis.support_rules:
            if name not in self.verifiers:
                raise ValueError(f"Unknown conflict-analysis verifier: {name}")
            if self.verifiers[name].backend in {"entities", "similarity"}:
                raise ValueError(f"{name}: auxiliary signals are not claim-support decisions")
            if self.conflict_analysis.enabled and not self.verifiers[name].enabled:
                raise ValueError(f"{name}: conflict-analysis verifier is disabled")
        if unknown_scales := set(self.prompt_signal_scales) - set(self.verifiers):
            raise ValueError(f"Unknown verifier names in prompt_signal_scales: {sorted(unknown_scales)}")
        if unknown_normalizers := set(self.prompt_score_normalization) - set(self.verifiers):
            raise ValueError(
                f"Unknown verifier names in prompt_score_normalization: {sorted(unknown_normalizers)}"
            )
        for condition, names in self.conditions.items():
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate signal in condition {condition}")
            unknown = set(names) - set(self.verifiers)
            if unknown:
                raise ValueError(f"Unknown signals in {condition}: {sorted(unknown)}")
        missing_prompts = set(self.conditions) - set(self.condition_prompts)
        if missing_prompts:
            raise ValueError(f"Missing condition_prompts for: {sorted(missing_prompts)}")
        extra_prompts = set(self.condition_prompts) - set(self.conditions)
        if extra_prompts:
            raise ValueError(f"Unknown conditions in condition_prompts: {sorted(extra_prompts)}")
        return self

    def prompt_path(self, condition: str) -> Path:
        if condition not in self.condition_prompts:
            raise ValueError(f"Unknown condition: {condition}")
        return self.path(self.condition_prompts[condition])

    def path(self, value: str | Path) -> Path:
        p = Path(os.path.expandvars(str(value))).expanduser()
        return p if p.is_absolute() else Path(self.project_root) / p

    def fingerprint(self) -> str:
        return digest(self.model_dump(mode="json"))


def merge(left: dict, right: dict) -> dict:
    result = copy.deepcopy(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path) -> Experiment:
    path = Path(path).resolve()
    fingerprints = {}

    def read(p: Path, stack: set[Path]):
        p = p.resolve()
        if p in stack:
            raise ValueError(f"Cyclic config inheritance: {p}")
        fingerprints[str(p)] = file_hash(p)
        raw = yaml.safe_load(p.read_text()) or {}
        parents = raw.pop("extends", [])
        parents = [parents] if isinstance(parents, str) else parents
        base = {}
        for parent in parents:
            base = merge(base, read(p.parent / parent, stack | {p}))
        return merge(base, raw)

    raw = read(path, set())
    raw = {k: v for k, v in raw.items() if not str(k).startswith("x-")}
    # All bundled configurations live in <project>/configs, regardless of current working directory.
    raw["project_root"] = str((path.parent / raw.get("project_root", "..")).resolve())
    raw["loaded_configs"] = fingerprints
    return Experiment.model_validate(raw)
