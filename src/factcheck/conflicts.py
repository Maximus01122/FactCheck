"""Offline, reference-relative diagnostics; never add these fields to judge inputs."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .io import digest, file_hash, read_jsonl, write_json, write_jsonl
from .metrics import metrics
from .schema import Signal
from .verifiers.units import sentences


def _analysis_sources():
    root = Path(__file__).parent
    return {
        name: file_hash(root / name)
        for name in (
            "conflicts.py",
            "metrics.py",
            "config.py",
            "schema.py",
            "io.py",
            "data.py",
            "prompts.py",
            "verifiers/units.py",
        )
    }


def _pattern(decisions):
    values = [x for x in decisions if x is not None]
    if len(values) < 2:
        return "insufficient_signals"
    if len(set(values)) > 1:
        return "disagreement"
    return "agree_supported" if values[0] == "supported" else "agree_not_supported"


def _signal(signal, rule):
    result = {
        "status": signal.status if signal else "absent",
        "score": signal.score if signal else None,
        "reason": signal.reason if signal else "No stored signal",
        "compared": rule is not None,
    }
    if result["status"] == "ok" and result["score"] is None:
        result["status"] = "no_score"
    if rule is None:
        return result
    result.update(rule=rule.model_dump(), decision=None, decisive_decision=None, uncertain=None)
    if result["status"] != "ok":
        return result
    score = result["score"]
    if not 0 <= score <= 1:
        result["status"] = "score_out_of_range"
        return result
    decision = "supported" if score >= rule.threshold else "not_supported"
    uncertain = bool(
        rule.uncertainty_margin > 0
        and rule.threshold - rule.uncertainty_margin <= score <= rule.threshold + rule.uncertainty_margin
    )
    result.update(decision=decision, decisive_decision=None if uncertain else decision, uncertain=uncertain)
    return result


def _predictions(rows, examples):
    indexed = {x["example_id"]: x for x in rows}
    if len(indexed) != len(rows) or set(indexed) != {e.id for e in examples}:
        raise ValueError("Conflict comparison needs exactly one prediction per example and condition")
    if len({r["condition"] for r in rows}) != 1:
        raise ValueError("Conflict comparison needs a single condition on each side")
    for e in examples:
        r = indexed[e.id]
        if (
            r["input_hash"] != digest(e.judge_input())
            or r["gold"] != e.gold.model_dump(mode="json")
            or r["dataset"] != e.dataset
            or r["group_id"] != e.group_id
            or r["split"] != e.split.value
        ):
            raise ValueError(f"Conflict prediction/input/reference mismatch: {e.id}")
    return indexed


def _judge(row):
    label = row["prediction"]["label"] if row["status"] == "ok" and row.get("prediction") else None
    return {"status": row["status"], "label": label, "correct": label == row["gold"]["label"]}


def conflict_examples(config, examples, signals, names, left=None, right=None):
    rules = config.conflict_analysis.support_rules
    if set(rules) - set(names):
        raise ValueError("Compared support verifiers must belong to the stored ensemble")
    if len({e.id for e in examples}) != len(examples) or set(signals) != {e.id for e in examples}:
        raise ValueError("Conflict inputs/signals must have the same unique example IDs")
    if (left is None) != (right is None):
        raise ValueError("Supply both judge conditions or neither")
    a = _predictions(left, examples) if left is not None else None
    b = _predictions(right, examples) if right is not None else None
    if a and left[0]["condition"] == right[0]["condition"]:
        raise ValueError("Judge conditions must differ")
    result = []
    for e in examples:
        detail = {name: _signal(signals[e.id].get(name), rules.get(name)) for name in names}
        reference = "supported" if e.gold.label == "SUPPORTS" else "not_supported"
        for name in rules:
            d = detail[name]
            d["reference_correct"] = d["decision"] == reference if d["decision"] else None
        decisions = [detail[name]["decision"] for name in rules]
        all_available = all(x is not None for x in decisions)
        row = {
            "example_id": e.id,
            "dataset": e.dataset,
            "group_id": e.group_id,
            "split": e.split.value,
            "input_hash": digest(e.judge_input()),
            "claim": e.claim,
            "source": [s.model_dump() for s in e.evidence],
            "gold_label": e.gold.label,
            "binary_reference": reference,
            "signals": detail,
            "pattern": _pattern(decisions),
            "decisive_pattern": _pattern([detail[name]["decisive_decision"] for name in rules]),
            "all_compared_available": all_available,
            "all_compared_reference_correct": all(detail[n]["reference_correct"] for n in rules)
            if all_available
            else None,
            "all_compared_reference_wrong": all(detail[n]["reference_correct"] is False for n in rules)
            if all_available
            else None,
        }
        if a is not None:
            ja, jb = _judge(a[e.id]), _judge(b[e.id])
            row["judge"] = {
                "left_condition": a[e.id]["condition"],
                "right_condition": b[e.id]["condition"],
                "left": ja,
                "right": jb,
                "transition": (
                    "both_correct"
                    if ja["correct"] and jb["correct"]
                    else "improved"
                    if jb["correct"]
                    else "harmed"
                    if ja["correct"]
                    else "both_wrong_or_invalid"
                ),
                "valid_label_changed": ja["label"] != jb["label"]
                if ja["label"] is not None and jb["label"] is not None
                else None,
            }
        result.append(row)
    return result


def _rate(rows, eligible, event, samples, seed):
    groups = defaultdict(lambda: [0, 0])
    for row in rows:
        value = groups[(row["dataset"], row["group_id"])]
        if eligible(row):
            value[1] += 1
            value[0] += int(event(row))
    values = np.array([groups[key] for key in sorted(groups)], dtype=int).reshape(-1, 2)
    numerator, denominator = values.sum(axis=0) if len(values) else (0, 0)
    draws = []
    if denominator and samples:
        rng = np.random.default_rng(seed)
        for _ in range(samples):
            n, d = values[rng.integers(len(values), size=len(values))].sum(axis=0)
            if d:
                draws.append(float(n / d))
    return {
        "numerator": int(numerator),
        "denominator": int(denominator),
        "rate": float(numerator / denominator) if denominator else None,
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist() if draws else None,
        "bootstrap_valid_samples": len(draws),
        "source_groups": len(groups),
    }


def _judge_summary(rows, left, right):
    if left is None:
        return None
    transitions = Counter(r["judge"]["transition"] for r in rows)
    return {
        "n": len(rows),
        "transitions": dict(transitions),
        "net_accuracy_gain": (transitions["improved"] - transitions["harmed"]) / len(rows) if rows else None,
        "left": metrics([left[r["example_id"]] for r in rows]),
        "right": metrics([right[r["example_id"]] for r in rows]),
    }


def conflict_summary(config, rows, names, left=None, right=None):
    rules = config.conflict_analysis.support_rules
    a = {r["example_id"]: r for r in left} if left is not None else None
    b = {r["example_id"]: r for r in right} if right is not None else None

    def aggregate(part):
        pairs = {}
        for x, y in combinations(sorted(rules), 2):

            def eligible(r, field="decision"):
                return all(r["signals"][n][field] is not None for n in (x, y))

            def conflict(r, field="decision"):
                return r["signals"][x][field] != r["signals"][y][field]

            matrix = {
                u: {v: 0 for v in ("supported", "not_supported")} for u in ("supported", "not_supported")
            }
            correctness = Counter()
            for r in part:
                if eligible(r):
                    sx, sy = r["signals"][x], r["signals"][y]
                    matrix[sx["decision"]][sy["decision"]] += 1
                    correctness[
                        "both_reference_correct"
                        if sx["reference_correct"] and sy["reference_correct"]
                        else "only_left_reference_correct"
                        if sx["reference_correct"]
                        else "only_right_reference_correct"
                        if sy["reference_correct"]
                        else "both_reference_wrong"
                    ] += 1
            pairs[f"{x}/{y}"] = {
                "left": x,
                "right": y,
                "threshold_disagreement": _rate(
                    part, eligible, conflict, config.bootstrap_samples, config.seed
                ),
                "decisive_disagreement": _rate(
                    part,
                    lambda r: eligible(r, "decisive_decision"),
                    lambda r: conflict(r, "decisive_decision"),
                    config.bootstrap_samples,
                    config.seed,
                ),
                "excluded_unavailable": sum(not eligible(r) for r in part),
                "excluded_uncertain_only": sum(
                    eligible(r) and not eligible(r, "decisive_decision") for r in part
                ),
                "decision_matrix": matrix,
                "reference_correctness": dict(correctness),
            }
        patterns = sorted({r["pattern"] for r in part})
        return {
            "n": len(part),
            "pattern_counts": dict(Counter(r["pattern"] for r in part)),
            "decisive_pattern_counts": dict(Counter(r["decisive_pattern"] for r in part)),
            "all_compared_reference_wrong": _rate(
                part,
                lambda r: r["all_compared_available"],
                lambda r: r["all_compared_reference_wrong"],
                config.bootstrap_samples,
                config.seed,
            ),
            "signal_availability": {
                name: dict(Counter(r["signals"][name]["status"] for r in part)) for name in names
            },
            "pairwise": pairs,
            "judge": _judge_summary(part, a, b),
            "judge_by_pattern": {
                p: _judge_summary([r for r in part if r["pattern"] == p], a, b) for p in patterns
            }
            if a is not None
            else {},
        }

    return {
        "analysis_config": config.conflict_analysis.model_dump(),
        "reference": "SUPPORTS versus {REFUTES, NOT ENOUGH INFO}; original labels remain intact",
        "comparison_scope": "Only explicitly configured support scores; auxiliary scores are not votes",
        "uncertainty_rule": "Closed threshold +/- margin band; margin=0 disables the uncertainty band",
        "judge_comparison_available": left is not None,
        "overall": aggregate(rows),
        "by_dataset": {
            ds: aggregate([r for r in rows if r["dataset"] == ds])
            for ds in sorted({r["dataset"] for r in rows})
        },
        "by_dataset_and_gold": {
            f"{ds}/{gold}": aggregate([r for r in rows if r["dataset"] == ds and r["gold_label"] == gold])
            for ds, gold in sorted({(r["dataset"], r["gold_label"]) for r in rows})
        },
        "note": "Exploratory, reference-relative diagnostics. Scores/thresholds are not calibrated probabilities. "
        "Cluster bootstrap resamples whole source-article groups; no multiplicity adjustment. "
        "Joint reference error is not disagreement. Judge transitions include invalid outputs as errors "
        "and do not establish that the model trusted a particular verifier.",
    }


def write_conflict_analysis(config, examples, signals, names, output, left=None, right=None, provenance=None):
    rows = conflict_examples(config, examples, signals, names, left, right)
    summary = conflict_summary(config, rows, names, left, right)
    rng = random.Random(config.seed)
    ordered = sorted(rows, key=lambda r: r["example_id"])
    random_part = rng.sample(ordered, min(config.conflict_analysis.review_random, len(ordered)))
    selected = {r["example_id"] for r in random_part}
    remaining = [r for r in ordered if r["pattern"] == "disagreement" and r["example_id"] not in selected]
    conflict_part = rng.sample(remaining, min(config.conflict_analysis.review_conflict, len(remaining)))
    review = [
        dict(r, selection_stratum=stratum)
        for stratum, part in (("random", random_part), ("conflict_enriched", conflict_part))
        for r in part
    ]
    summary["review_sample"] = {
        "requested_random": config.conflict_analysis.review_random,
        "requested_additional_conflict": config.conflict_analysis.review_conflict,
        "actual_random": len(random_part),
        "actual_additional_conflict": len(conflict_part),
        "note": "Diagnostic selection, not a population prevalence sample; original references remain unchanged",
    }
    summary["provenance"] = dict(
        provenance or {},
        analysis_code_sha256=file_hash(Path(__file__)),
        analysis_source_files=_analysis_sources(),
        analysis_config_files=config.loaded_configs,
        seed=config.seed,
        bootstrap_samples=config.bootstrap_samples,
    )
    output = Path(output)
    write_jsonl(output / "examples.jsonl", rows)
    write_jsonl(output / "review_sample.jsonl", review)
    summary["examples_sha256"] = file_hash(output / "examples.jsonl")
    summary["review_sample_sha256"] = file_hash(output / "review_sample.jsonl")
    write_json(output / "summary.json", summary)
    return output


def analyze_pilot_run(config, run):
    """Reanalyse immutable saved results without importing or running any model backend."""
    from .data import load_examples

    run = config.path(run)
    state = json.loads((run / "pilot_state.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    if state.get("phase") != "complete":
        raise ValueError("Offline conflict reanalysis requires a completed pilot")
    if not config.conflict_analysis.enabled:
        raise ValueError("Enable conflict_analysis in the analysis configuration")
    data_path = config.path(config.artifacts_dir) / "data/pilot_evaluation.jsonl"
    if file_hash(data_path) != manifest["inputs"]["data"]:
        raise ValueError("Pilot input data changed")
    examples = load_examples(config, "pilot_evaluation")
    if [e.id for e in examples] != manifest["inputs"]["example_ids"]:
        raise ValueError("Pilot example selection changed")
    feature = run / "features_snapshot/pilot_evaluation.jsonl"
    feature_manifest = feature.with_suffix(".manifest.json")
    receipt = json.loads(feature_manifest.read_text())
    if file_hash(feature) != state["features_sha256"] or file_hash(feature) != receipt["sha256"]:
        raise ValueError("Frozen pilot features changed")
    stored = read_jsonl(feature)
    indexed = {r["example_id"]: r for r in stored}
    if len(indexed) != len(stored) or set(indexed) != {e.id for e in examples}:
        raise ValueError("Frozen pilot features have different example IDs")
    baseline, ensemble = manifest["inputs"]["conditions"]
    names = manifest["config"]["conditions"][ensemble]
    signals = {}
    for e in examples:
        r = indexed[e.id]
        if r["input_hash"] != digest({"input": e.judge_input(), "sentences": sentences(e)}):
            raise ValueError("Frozen feature input changed")
        signals[e.id] = {n: Signal.model_validate(r["signals"][n]) for n in names}
    paths = [
        feature,
        feature_manifest,
        data_path,
        config.path(state["judge_only_run"]) / "predictions.jsonl",
        config.path(state["judge_with_signals_run"]) / "predictions.jsonl",
    ]
    source = {str(p): file_hash(p) for p in paths}
    left, right = read_jsonl(paths[-2]), read_jsonl(paths[-1])
    if {r["condition"] for r in left} != {baseline} or {r["condition"] for r in right} != {ensemble}:
        raise ValueError("Saved pilot judge conditions changed")
    identity = digest(
        {
            "sources": source,
            "rules": config.conflict_analysis.model_dump(),
            "code": _analysis_sources(),
            "seed": config.seed,
            "bootstrap_samples": config.bootstrap_samples,
        }
    )
    return write_conflict_analysis(
        config,
        examples,
        signals,
        names,
        run / "conflict_reanalysis" / identity[:16],
        left,
        right,
        provenance={
            "source_files": source,
            "pilot_manifest_sha256": file_hash(run / "manifest.json"),
            "analysis_identity": identity,
        },
    )
