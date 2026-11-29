from __future__ import annotations

import json
import shutil
import time

from .data import load_examples, prepare
from .conflicts import write_conflict_analysis
from .evaluation import evaluate
from .io import digest, file_hash, read_jsonl, write_json, write_jsonl
from .metrics import paired_compare, report
from .models import HFJudge, adapter_identity
from .resources import resolve_models
from .runtime import create_run
from .verifiers.base import load_features, save_features, score_examples


def preflight_workers(config, names):
    """Catch missing local legacy setup before spending a full baseline inference run."""
    missing = []
    for name in names:
        spec = config.verifiers[name]
        if spec.backend not in {"alignscore", "qafacteval"} and not spec.options.get("command"):
            continue
        command = spec.options.get("command", [])
        if not command:
            missing.append(f"{name}: worker command is not configured")
            continue
        executable = command[0].replace("${FACTCHECK_PROJECT_ROOT}", config.project_root)
        if not config.path(executable).is_file() and shutil.which(executable) is None:
            missing.append(f"{name}: worker executable is not installed ({executable})")
        if spec.options.get("repository_path") and not config.path(spec.options["repository_path"]).is_dir():
            missing.append(f"{name}: pinned original repository is missing")
        if (
            spec.options.get("container_image_path")
            and not config.path(spec.options["container_image_path"]).is_file()
        ):
            missing.append(f"{name}: configured container image is missing")
        if (
            spec.options.get("models_path")
            and not (config.path(spec.options["models_path"]) / "receipt.json").is_file()
        ):
            missing.append(f"{name}: original model artifacts/receipt.json are missing")
    if missing:
        raise RuntimeError(
            "Pilot setup incomplete before model loading: "
            + "; ".join(missing)
            + ". Follow the worker setup in README.md. Judge-only evaluation can be run separately with --conditions J0."
        )


def run_pilot(
    config,
    resume_run=None,
    judge_factory=HFJudge,
    stop_after=None,
    use_signal_parts=False,
    on_run_created=None,
):
    """Exactly two judge runs, with the complete signal pass strictly between them."""
    if config.data.get("provider") != "vitaminc":
        raise ValueError("Pilot requires the VitaminC dataset configuration")
    if config.evaluation.get("limit"):
        raise ValueError("Pilot evaluates the complete prepared sample; evaluation.limit is not allowed")
    baseline = config.evaluation.get("pilot_baseline", "J0")
    ensemble = config.evaluation.get("pilot_ensemble", "JE")
    if baseline == ensemble or set(config.conditions) != {baseline, ensemble}:
        raise ValueError("Pilot requires exactly one baseline and one ensemble condition")
    if config.conditions[baseline] or not config.conditions[ensemble]:
        raise ValueError("Baseline must have no signals; ensemble must have configured signals")
    if config.conflict_analysis.enabled and set(config.conflict_analysis.support_rules) - set(
        config.conditions[ensemble]
    ):
        raise ValueError("Conflict-analysis verifiers must belong to the pilot ensemble")
    # A resumed ensemble can use its frozen features without any live legacy worker.
    if not resume_run:
        preflight_workers(config, config.conditions[ensemble])
    data_path = config.path(config.artifacts_dir) / "data"
    if not (data_path / "dataset_manifest.json").exists():
        prepare(config)
    examples = load_examples(config, "pilot_evaluation")
    if len(examples) != config.data.get("sample_size", 1000):
        raise ValueError("Prepared pilot size differs from the configured sample size")
    if any(
        e.dataset != "VitaminC"
        or e.metadata.get("original_split") != "test"
        or e.metadata.get("revision_type") not in config.data.get("revision_types", ["real"])
        for e in examples
    ):
        raise ValueError("Pilot contains data outside the specified VitaminC test sample")
    lock = resolve_models(config)
    adapter = str(config.path(config.judge.adapter)) if config.judge.adapter else None
    inputs = {
        "data": file_hash(data_path / "pilot_evaluation.jsonl"),
        "sample_manifest": file_hash(data_path / "pilot_manifest.json"),
        "example_ids": [e.id for e in examples],
        "conditions": [baseline, ensemble],
    }
    run = create_run(
        config, "pilot", inputs, lock | {"judge_adapter_files": adapter_identity(adapter)}, resume_run
    )
    if on_run_created:
        on_run_created(run)
    state_path = run / "pilot_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"phase": "created"}
    state.setdefault("stage_seconds", {})
    if state.get("phase") == "complete":
        return run

    def remember_child(key):
        def callback(path):
            state[key] = str(path)
            write_json(state_path, state)

        return callback

    def complete_child(key):
        if not state.get(key):
            return False
        completion = config.path(state[key]) / "completion.json"
        return completion.exists() and json.loads(completion.read_text()).get("complete", False)

    try:
        state["phase"] = "judge_only"
        state.pop("error", None)
        write_json(state_path, state)
        if not complete_child("judge_only_run"):
            start = time.monotonic()
            evaluate(
                config,
                "pilot_evaluation",
                [baseline],
                state.get("judge_only_run"),
                judge_factory,
                remember_child("judge_only_run"),
            )
            state["stage_seconds"]["judge_only"] = (
                state["stage_seconds"].get("judge_only", 0.0) + time.monotonic() - start
            )
        if not complete_child("judge_only_run"):
            raise RuntimeError("Judge-only run did not process every pilot example")
        if stop_after == "judge_only":
            state["phase"] = "judge_only_complete"
            write_json(state_path, state)
            return run
        state["phase"] = "signals"
        write_json(state_path, state)
        feature_path = run / "features_snapshot" / "pilot_evaluation.jsonl"
        names = config.conditions[ensemble]
        if state.get("features_sha256"):
            if file_hash(feature_path) != state["features_sha256"]:
                raise ValueError("Frozen pilot features changed; refusing to mix conditions")
            load_features(config, "pilot_evaluation", examples, lock, names, feature_path)
        else:
            start = time.monotonic()
            producers = None
            if use_signal_parts:
                from .pilot_parts import merge_pilot_parts

                signals, identities, producers = merge_pilot_parts(config, run, examples, lock, names)
            else:
                signals, identities = score_examples(config, examples, lock, names)
            path = save_features(config, "pilot_evaluation", examples, signals, identities)
            if producers is not None:
                receipt_path = path.with_suffix(".manifest.json")
                receipt = json.loads(receipt_path.read_text())
                receipt["producer_parts"] = producers
                write_json(receipt_path, receipt)
            feature_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, feature_path)
            shutil.copy2(path.with_suffix(".manifest.json"), feature_path.with_suffix(".manifest.json"))
            state["features_sha256"] = file_hash(feature_path)
            state["stage_seconds"]["signals"] = time.monotonic() - start
        if config.conflict_analysis.enabled:
            state["phase"] = "conflict_analysis"
            write_json(state_path, state)
            signals, _ = load_features(config, "pilot_evaluation", examples, lock, names, feature_path)
            output = write_conflict_analysis(
                config,
                examples,
                signals,
                names,
                run / "conflict_analysis",
                provenance={"features_sha256": state["features_sha256"], "phase": "signals_only"},
            )
            state["conflict_analysis"] = str(output)
        state["phase"] = "judge_with_signals"
        write_json(state_path, state)
        if not complete_child("judge_with_signals_run"):
            start = time.monotonic()
            evaluate(
                config,
                "pilot_evaluation",
                [ensemble],
                state.get("judge_with_signals_run"),
                judge_factory,
                remember_child("judge_with_signals_run"),
                features_path=feature_path,
            )
            state["stage_seconds"]["judge_with_signals"] = (
                state["stage_seconds"].get("judge_with_signals", 0.0) + time.monotonic() - start
            )
        if not complete_child("judge_with_signals_run"):
            raise RuntimeError("Ensemble run did not process every pilot example")
        left = read_jsonl(config.path(state["judge_only_run"]) / "predictions.jsonl")
        right = read_jsonl(config.path(state["judge_with_signals_run"]) / "predictions.jsonl")
        rows = left + right
        write_jsonl(run / "predictions.jsonl", rows)
        write_json(run / "metrics.json", report(rows))
        comparison = paired_compare(left, right, config.bootstrap_samples, config.seed)
        comparison.update(
            left_condition=baseline,
            right_condition=ensemble,
            generation_configuration_sha256=digest(config.judge.model_dump(mode="json")),
        )
        write_json(run / "comparison.json", comparison)
        if config.conflict_analysis.enabled:
            write_conflict_analysis(
                config,
                examples,
                signals,
                names,
                run / "conflict_analysis",
                left,
                right,
                provenance={
                    "features_sha256": state["features_sha256"],
                    "phase": "paired_judge_comparison",
                    "left_predictions_sha256": file_hash(
                        config.path(state["judge_only_run"]) / "predictions.jsonl"
                    ),
                    "right_predictions_sha256": file_hash(
                        config.path(state["judge_with_signals_run"]) / "predictions.jsonl"
                    ),
                },
            )
        state["phase"] = "complete"
        state["predictions_per_condition"] = len(examples)
        write_json(state_path, state)
    except BaseException as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
        write_json(state_path, state)
        raise
    return run
