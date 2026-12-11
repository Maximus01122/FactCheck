import json

import pytest
from pydantic import ValidationError

from factcheck.config import ConflictAnalysisSpec, Experiment, ModelSpec, SupportDecisionRule, VerifierSpec
from factcheck.conflicts import conflict_examples, conflict_summary, write_conflict_analysis
from factcheck.io import digest, read_jsonl
from factcheck.schema import Gold, Signal


def rule(**changes):
    return SupportDecisionRule(
        threshold=changes.pop("threshold", 0.5), origin="fixed_exploratory_test", **changes
    )


def config(tmp_path):
    return Experiment(
        project_root=str(tmp_path),
        judge=ModelSpec(id="fixture"),
        bootstrap_samples=40,
        verifiers={
            n: VerifierSpec(backend=b)
            for n, b in (("a", "minicheck"), ("b", "alignscore"), ("entities", "entities"))
        },
        conflict_analysis=ConflictAnalysisSpec(
            enabled=True,
            support_rules={"a": rule(uncertainty_margin=0.05), "b": rule(uncertainty_margin=0.05)},
            review_random=2,
            review_conflict=2,
        ),
    )


def sig(name, score=None, status="ok"):
    return Signal(name=name, status=status, score=score, semantics="synthetic fixture")


def cases(example):
    labels = [
        "SUPPORTS",
        "REFUTES",
        "NOT ENOUGH INFO",
        "SUPPORTS",
        "SUPPORTS",
        "REFUTES",
        "REFUTES",
        "REFUTES",
        "NOT ENOUGH INFO",
    ]
    examples = [
        example.model_copy(
            update={"id": str(i), "group_id": str(i), "gold": Gold(label=label, origin="fixture")}
        )
        for i, label in enumerate(labels)
    ]
    values = [
        (0.9, 0.1),
        (0.0, 0.1),
        (0.8, 0.9),
        (None, 0.0),
        (0.49, 0.9),
        (None, 0.6),
        (None, 0.1),
        (1.2, 0.8),
        (0.0, None),
    ]
    signals = {
        e.id: {"a": sig("a", a), "b": sig("b", b), "entities": sig("entities", 1.0)}
        for e, (a, b) in zip(examples, values)
    }
    signals["3"]["a"] = sig("a", status="missing")
    signals["5"]["a"] = sig("a", status="error")
    del signals["8"]["b"]
    return examples, signals


def predictions(examples, condition):
    return [
        {
            "example_id": e.id,
            "condition": condition,
            "dataset": e.dataset,
            "group_id": e.group_id,
            "split": e.split.value,
            "input_hash": digest(e.judge_input()),
            "gold": e.gold.model_dump(),
            "status": "ok",
            "prediction": {"label": e.gold.label},
            "json_valid": True,
            "schema_valid": True,
        }
        for e in examples
    ]


def test_compatible_decisions_have_explicit_denominators_and_auxiliary_scores_are_not_votes(
    tmp_path, example
):
    cfg = config(tmp_path)
    examples, signals = cases(example)
    rows = conflict_examples(cfg, examples, signals, ["a", "b", "entities"])
    summary = conflict_summary(cfg, rows, ["a", "b", "entities"])
    pair = summary["overall"]["pairwise"]["a/b"]
    assert pair["threshold_disagreement"]["numerator"] == 2
    assert pair["threshold_disagreement"]["denominator"] == 4
    assert pair["threshold_disagreement"]["rate"] == 0.5
    assert pair["decisive_disagreement"]["numerator"] == 1
    assert pair["decisive_disagreement"]["denominator"] == 3
    assert pair["excluded_unavailable"] == 5
    assert pair["excluded_uncertain_only"] == 1
    assert pair["reference_correctness"] == {
        "only_left_reference_correct": 1,
        "both_reference_correct": 1,
        "both_reference_wrong": 1,
        "only_right_reference_correct": 1,
    }
    assert rows[1]["signals"]["a"]["score"] == 0.0
    assert rows[1]["signals"]["a"]["decision"] == "not_supported"
    assert rows[1]["pattern"] == "agree_not_supported"  # Entity=1 is not an opposing vote.
    assert rows[2]["pattern"] == "agree_supported"
    assert rows[2]["all_compared_reference_wrong"] is True
    assert rows[3]["all_compared_reference_wrong"] is None  # Not "all wrong" when one is missing.
    assert rows[3]["pattern"] == "insufficient_signals"
    assert rows[6]["signals"]["a"]["status"] == "no_score"
    assert rows[7]["signals"]["a"]["status"] == "score_out_of_range"
    assert rows[8]["signals"]["b"]["status"] == "absent"
    assert rows[1]["gold_label"] == "REFUTES" and rows[2]["gold_label"] == "NOT ENOUGH INFO"
    assert summary["judge_comparison_available"] is False


@pytest.mark.parametrize("score,decision", [(0.45, "not_supported"), (0.5, "supported"), (0.55, "supported")])
def test_uncertainty_includes_band_boundaries_and_retains_threshold_decision(
    tmp_path, example, score, decision
):
    cfg = config(tmp_path)
    row = conflict_examples(
        cfg, [example], {example.id: {"a": sig("a", score), "b": sig("b", 0.9)}}, ["a", "b"]
    )[0]
    assert row["signals"]["a"]["decision"] == decision
    assert row["signals"]["a"]["uncertain"] is True
    assert row["signals"]["a"]["decisive_decision"] is None
    cfg.conflict_analysis.support_rules["a"].uncertainty_margin = 0
    row = conflict_examples(
        cfg, [example], {example.id: {"a": sig("a", score), "b": sig("b", 0.9)}}, ["a", "b"]
    )[0]
    assert row["signals"]["a"]["decisive_decision"] == decision


def test_no_available_pair_has_null_rate_not_zero(tmp_path, example):
    cfg = config(tmp_path)
    rows = conflict_examples(cfg, [example], {example.id: {}}, ["a", "b"])
    rate = conflict_summary(cfg, rows, ["a", "b"])["overall"]["pairwise"]["a/b"]["threshold_disagreement"]
    assert rate["denominator"] == 0 and rate["rate"] is None and rate["ci95"] is None


def test_bootstrap_resamples_whole_article_groups(tmp_path, example):
    cfg = config(tmp_path)
    examples, signals = cases(example)
    examples = [e.model_copy(update={"group_id": "same_article"}) for e in examples]
    rows = conflict_examples(cfg, examples, signals, ["a", "b"])
    rate = conflict_summary(cfg, rows, ["a", "b"])["overall"]["pairwise"]["a/b"]["threshold_disagreement"]
    assert rate["source_groups"] == 1
    assert rate["ci95"] == [0.5, 0.5]  # Individual-example resampling would spuriously vary.


def test_judge_transitions_include_invalid_outputs_and_validate_pairing(tmp_path, example):
    cfg = config(tmp_path)
    examples, signals = cases(example)
    left, right = predictions(examples, "M0"), predictions(examples, "M2")
    left[0].update(status="error", prediction=None, schema_valid=False)
    right[1].update(status="error", prediction=None, schema_valid=False)
    rows = conflict_examples(cfg, examples, signals, ["a", "b"], left, right)
    result = conflict_summary(cfg, rows, ["a", "b"], left, right)
    assert rows[0]["judge"]["transition"] == "improved"
    assert rows[1]["judge"]["transition"] == "harmed"
    assert rows[1]["judge"]["valid_label_changed"] is None
    assert result["overall"]["judge"]["net_accuracy_gain"] == 0
    assert result["overall"]["judge"]["right"]["n"] == len(examples)
    right[0]["input_hash"] = "different source"
    with pytest.raises(ValueError, match="mismatch"):
        conflict_examples(cfg, examples, signals, ["a", "b"], left, right)


def test_review_selection_is_reproducible_unique_and_labelled_as_enriched(tmp_path, example):
    cfg = config(tmp_path)
    examples, signals = cases(example)
    out = write_conflict_analysis(cfg, examples, signals, ["a", "b"], tmp_path / "analysis")
    first = (out / "review_sample.jsonl").read_bytes()
    write_conflict_analysis(cfg, list(reversed(examples)), signals, ["a", "b"], out)
    assert (out / "review_sample.jsonl").read_bytes() == first
    selected = read_jsonl(out / "review_sample.jsonl")
    assert len({r["example_id"] for r in selected}) == len(selected)
    assert all(
        r["pattern"] == "disagreement" for r in selected if r["selection_stratum"] == "conflict_enriched"
    )
    assert json.loads((out / "summary.json").read_text())["review_sample"]["actual_random"] == 2


def test_invalid_rules_are_rejected_before_model_inference(tmp_path):
    cfg = config(tmp_path).model_dump()
    cfg["conflict_analysis"]["support_rules"]["entities"] = rule().model_dump()
    with pytest.raises(ValidationError, match="auxiliary"):
        Experiment.model_validate(cfg)
    with pytest.raises(ValidationError, match="Uncertainty band"):
        rule(threshold=0.99, uncertainty_margin=0.05)
    with pytest.raises(ValidationError, match="at least two"):
        ConflictAnalysisSpec(enabled=True, support_rules={"a": rule()})
