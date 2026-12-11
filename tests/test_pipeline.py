import json

import pytest

from factcheck.evaluation import evaluate
from factcheck.io import read_jsonl
from factcheck.schema import Split


class FixtureJudge:
    calls = 0

    def __init__(self, spec):
        pass

    def generate(self, messages):
        type(self).calls += 1
        return {
            "text": '{"label":"SUPPORTS","explanation":null,"evidence_ids":[]}',
            "input_tokens": 20,
            "output_tokens": 10,
        }

    def close(self):
        pass


def test_evaluate_persists_and_resumes_without_regeneration(project, monkeypatch):
    monkeypatch.setattr(
        "factcheck.evaluation.resolve_models",
        lambda c: {"judge": {"id": c.judge.id, "revision": c.judge.revision}},
    )
    FixtureJudge.calls = 0
    run = evaluate(project, Split.DEVELOPMENT, judge_factory=FixtureJudge)
    rows = read_jsonl(run / "predictions.jsonl")
    assert len(rows) == 2 and all(r["gold"] and r["raw_response"] for r in rows)
    assert FixtureJudge.calls == 2
    evaluate(project, Split.DEVELOPMENT, resume_run=str(run), judge_factory=FixtureJudge)
    assert FixtureJudge.calls == 2
    assert (
        json.loads((run / "metrics.json").read_text())["by_condition_and_dataset"]["M0/synthetic"]["accuracy"]
        == 1.0
    )


def test_test_partition_is_reserved(project):
    with pytest.raises(ValueError, match="reserved"):
        evaluate(project, "test", judge_factory=FixtureJudge)


def test_truncated_raw_response_is_retained(project, monkeypatch):
    monkeypatch.setattr(
        "factcheck.evaluation.resolve_models",
        lambda c: {"judge": {"id": c.judge.id, "revision": c.judge.revision}},
    )

    class Truncated(FixtureJudge):
        def generate(self, messages):
            return {"text": '{"label":', "truncated": True}

    run = evaluate(project, "development", judge_factory=Truncated)
    rows = read_jsonl(run / "predictions.jsonl")
    assert all(r["status"] == "error" and r["raw_response"] == '{"label":' for r in rows)


def test_json_syntax_and_schema_are_measured_separately(project, monkeypatch):
    monkeypatch.setattr(
        "factcheck.evaluation.resolve_models",
        lambda c: {"judge": {"id": c.judge.id, "revision": c.judge.revision}},
    )

    class FormatJudge(FixtureJudge):
        def generate(self, messages):
            payload = json.loads(messages[1]["content"])
            if payload["source"][0]["text"].startswith("development_0"):
                return {"text": '{"label":"SUPPORTS","explanation":null,"evidence_ids":[]}'}
            return {"text": '{"label":"SUPPORTS"}'}

    run = evaluate(project, "development", judge_factory=FormatJudge)
    results = read_jsonl(run / "predictions.jsonl")
    assert all(r["json_valid"] for r in results)
    assert sum(r["schema_valid"] for r in results) == 1
    metrics = json.loads((run / "metrics.json").read_text())["by_condition_and_dataset"]["M0/synthetic"]
    assert metrics["json_valid_rate"] == 1.0 and metrics["schema_valid_rate"] == 0.5
    assert metrics["accuracy"] == 0.5 and metrics["accuracy_on_valid_outputs"] == 1.0
