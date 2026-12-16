from __future__ import annotations

import time

from .data import load_examples
from .io import digest, file_hash, write_json, write_jsonl
from .metrics import report
from .models import HFJudge, adapter_identity
from .prompts import BinaryJudgment, normalization_details, parse_judgment, prompt_messages, strict_json
from .resources import resolve_models, resolved_spec
from .runtime import Store, create_run, seed_all
from .schema import Judgment, Prediction, Split
from .verifiers.base import load_features


def condition_names(config, names=None):
    names = names or list(config.conditions)
    if not names or set(names) - set(config.conditions):
        raise ValueError("Select known, nonempty experimental conditions")
    return names


def evaluate(
    config,
    split,
    conditions=None,
    resume_run=None,
    judge_factory=HFJudge,
    on_run_created=None,
    features_path=None,
    datasets=None,
):
    split = Split(split).value
    if split == "test" and config.evaluation.get("phase") != "final":
        raise ValueError(
            "Official test is reserved: set evaluation.phase: final in a dedicated final-evaluation config"
        )
    names = condition_names(config, conditions)
    examples = load_examples(config, split)
    dataset_filter = datasets or config.evaluation.get("datasets")
    if dataset_filter:
        allowed = set(dataset_filter)
        examples = [e for e in examples if e.dataset in allowed]
    limit = config.evaluation.get("limit")
    if limit:
        if split == "test" and not config.evaluation.get("allow_smoke_limit"):
            raise ValueError("Final test cannot use an arbitrary limit")
        examples = examples[:limit]
    if not examples:
        raise ValueError("No examples in selected partition")
    lock = resolve_models(config)
    signals = sorted({s for n in names for s in config.conditions[n]})
    features, identities = load_features(config, split, examples, lock, signals, features_path)
    spec = resolved_spec(config, lock, "judge")
    if spec.adapter:
        spec = spec.model_copy(update={"adapter": str(config.path(spec.adapter))})
    lock = lock | {"judge_adapter_files": adapter_identity(spec.adapter)}
    data_path = config.path(config.artifacts_dir) / "data" / f"{split}.jsonl"
    inputs = {
        "data": file_hash(data_path),
        "features": identities,
        "conditions": names,
        "selected_examples": [e.id for e in examples],
        "condition_prompts": {c: file_hash(config.prompt_path(c)) for c in names},
    }
    run = create_run(config, "evaluate", inputs, lock, resume_run)
    schema_model = BinaryJudgment if config.label_mode == "binary_supported" else Judgment
    write_json(run / "judgment_schema.json", schema_model.model_json_schema())
    if on_run_created:
        on_run_created(run)
    print(f"Run: {run}", flush=True)
    store = Store(run / "predictions.sqlite")
    judge = None
    try:
        seed_all(config.seed, config.deterministic_algorithms)
        for index, e in enumerate(examples):
            for condition in names:
                key = digest([e.id, condition])
                if store.get(key) is not None:
                    continue
                if judge is None:
                    judge = judge_factory(spec)
                supplied = {s: features[e.id][s] for s in config.conditions[condition]}
                template = config.prompt_path(condition).read_text()
                messages = prompt_messages(
                    template, e, supplied, config.prompt_signal_scales, config.prompt_score_normalization
                )
                # Same per-example generation seed across conditions; order/resume independent.
                generation_seed = config.seed if config.generation_seed is None else config.generation_seed
                seed_all(
                    generation_seed + int(digest(e.id)[:8], 16) % 1000000, config.deterministic_algorithms
                )
                start = time.monotonic()
                raw = None
                generation = {}
                json_valid = schema_valid = False
                try:
                    generation = judge.generate(messages)
                    raw = generation["text"]
                    if generation.get("generation_config"):
                        write_json(run / "generation_config.json", generation["generation_config"])
                    strict_json(raw)
                    json_valid = True
                    prediction = parse_judgment(raw, {ev.id for ev in e.evidence}, config.label_mode)
                    schema_valid = True
                    if generation.get("truncated"):
                        raise ValueError(
                            "Generation reached max_new_tokens without EOS; partial raw output is saved"
                        )
                    status, error = "ok", None
                except Exception as exc:
                    prediction, status, error = None, "error", f"{type(exc).__name__}: {exc}"
                result = Prediction(
                    example_id=e.id,
                    dataset=e.dataset,
                    group_id=e.group_id,
                    split=e.split,
                    condition=condition,
                    input_hash=digest(e.judge_input()),
                    prompt_hash=digest(messages),
                    status=status,
                    json_valid=json_valid,
                    schema_valid=schema_valid,
                    gold=e.gold,
                    prediction=prediction,
                    raw_response=raw,
                    signals=supplied,
                    error=error,
                    elapsed_seconds=time.monotonic() - start,
                    input_tokens=generation.get("input_tokens"),
                    output_tokens=generation.get("output_tokens"),
                    metadata={
                        "claim_words": len(e.claim.split()),
                        "judge_revision": spec.revision,
                        "generation": spec.model_dump(mode="json"),
                        "prompt_score_normalization": normalization_details(
                            supplied, config.prompt_score_normalization
                        ),
                    },
                )
                store.put(key, result.model_dump(mode="json"))
            if (index + 1) % 25 == 0:
                print(f"Evaluated through {e.id}", flush=True)
    finally:
        if judge:
            judge.close()
        rows = store.values()
        write_jsonl(run / "predictions.jsonl", rows)
        write_json(run / "metrics.json", report(rows))
        write_json(
            run / "completion.json",
            {
                "expected_predictions": len(examples) * len(names),
                "stored_predictions": len(rows),
                "complete": len(rows) == len(examples) * len(names),
            },
        )
        store.close()
    return run
