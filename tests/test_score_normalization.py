import json

import pytest
from pydantic import ValidationError

from factcheck.config import ScoreNormalization, VerifierSpec
from factcheck.evaluation import evaluate
from factcheck.io import read_jsonl
from factcheck.metrics import normalization_report
from factcheck.prompts import normalization_details, normalized_score
from factcheck.schema import Signal
from factcheck.verifiers.base import save_features, signal_identity


@pytest.mark.parametrize(
    "raw,expected,clipped",
    [
        (None, None, False),
        (-0.5, 0.0, True),
        (0.0, 0.0, False),
        (1.0, 0.2, False),
        (2.1, 0.42, False),
        (5.0, 1.0, False),
        (5.5, 1.0, True),
    ],
)
def test_fixed_qafacteval_mapping(raw, expected, clipped):
    rule = ScoreNormalization(input_min=0, input_max=5)
    signal = Signal(
        name="qafacteval", status="missing" if raw is None else "ok", score=raw, semantics="fixture"
    )
    assert normalized_score(raw, rule) == (pytest.approx(expected) if expected is not None else None)
    details = normalization_details({"qafacteval": signal}, {"qafacteval": rule})["qafacteval"]
    assert details == {
        "raw_score": raw,
        "score": pytest.approx(expected) if expected is not None else None,
        "clipped": clipped,
    }
    assert signal.score == raw


def test_no_normalization_retains_native_scale():
    assert normalized_score(2.1) == 2.1
    assert normalized_score(None) is None


def test_invalid_input_range_is_rejected():
    with pytest.raises(ValidationError, match="input_max > input_min"):
        ScoreNormalization(input_min=5, input_max=5)


def test_clipping_summary_keeps_denominators():
    items = [
        {"raw_score": None, "score": None, "clipped": False},
        {"raw_score": 2.1, "score": 0.42, "clipped": False},
        {"raw_score": 6.0, "score": 1.0, "clipped": True},
    ]
    rows = [{"metadata": {"prompt_score_normalization": {"qafacteval": d}}} for d in items]
    result = normalization_report(rows)["qafacteval"]
    assert result == {
        "available_scores": 2,
        "missing_scores": 1,
        "clipped_scores": 1,
        "clipped_fraction": 0.5,
        "raw_minimum": 2.1,
        "raw_maximum": 6.0,
    }


def test_evaluation_sends_normalized_score_and_retains_raw_result(project, monkeypatch):
    from factcheck.data import load_examples

    project.verifiers = {"qafacteval": VerifierSpec(backend="fixture")}
    project.conditions = {"M0": [], "M1": ["qafacteval"]}
    project.condition_prompts = {"M0": "prompts/m0.txt", "M1": "prompts/m1.txt"}
    project.prompt_signal_scales = {"qafacteval": "0-1; higher=more consistent"}
    project.prompt_score_normalization = {"qafacteval": ScoreNormalization(input_min=0, input_max=5)}
    examples = load_examples(project, "development")
    values = {
        e.id: {"qafacteval": Signal(name="qafacteval", status="ok", score=2.1, semantics="fixture")}
        for e in examples
    }
    lock = {"judge": {"id": project.judge.id, "revision": project.judge.revision}}
    identities = {"qafacteval": signal_identity(project, lock, "qafacteval")}
    save_features(project, "development", examples, values, identities)
    monkeypatch.setattr("factcheck.evaluation.resolve_models", lambda c: lock)

    class Judge:
        def __init__(self, spec):
            pass

        def generate(self, messages):
            data = json.loads(messages[1]["content"])["verifier_signals"]["qafacteval"]
            assert data == {"score": pytest.approx(0.42), "scale": "0-1; higher=more consistent"}
            assert "raw_score" not in messages[1]["content"]
            return {"text": '{"label":"SUPPORTS","explanation":null,"evidence_ids":[]}'}

        def close(self):
            pass

    run = evaluate(project, "development", ["M1"], judge_factory=Judge)
    for row in read_jsonl(run / "predictions.jsonl"):
        assert row["status"] == "ok"
        assert row["signals"]["qafacteval"]["score"] == 2.1
        assert row["metadata"]["prompt_score_normalization"]["qafacteval"] == {
            "raw_score": 2.1,
            "score": pytest.approx(0.42),
            "clipped": False,
        }
    result = json.loads((run / "metrics.json").read_text())["by_condition_and_dataset"]["M1/synthetic"]
    assert result["prompt_score_normalization"]["qafacteval"]["clipped_scores"] == 0
