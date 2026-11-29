import json

import pytest

from factcheck.config import ConflictAnalysisSpec, SupportDecisionRule, VerifierSpec
from factcheck.conflicts import analyze_pilot_run
from factcheck.data import prepare
from factcheck.io import read_jsonl, write_json, write_jsonl
from factcheck.pilot import run_pilot
from factcheck.schema import Signal


@pytest.fixture
def pilot_project(project, monkeypatch):
    rows = read_jsonl(project.path("canonical.jsonl"))
    for r in rows:
        if r["split"] == "pilot_evaluation":
            r["dataset"] = "VitaminC"
            r["metadata"] = {"original_split": "test", "revision_type": "real", "case_id": r["id"]}
    write_jsonl(project.path("canonical.jsonl"), rows)
    project.data.update(provider="vitaminc", sample_size=2, revision_types=["real"])
    project.conditions = {"J0": [], "JE": ["cue"]}
    project.verifiers = {"cue": VerifierSpec(backend="fixture")}
    prepare(project)
    write_json(project.path("artifacts/data/pilot_manifest.json"), {"fixture": True, "count": 2})

    def locked(c):
        return {"judge": {"id": c.judge.id, "revision": c.judge.revision}}

    monkeypatch.setattr("factcheck.pilot.resolve_models", locked)
    monkeypatch.setattr("factcheck.evaluation.resolve_models", locked)
    return project


def components(events, monkeypatch, interrupt=False):
    class Judge:
        count = 0
        armed = interrupt

        def __init__(self, spec):
            pass

        def generate(self, messages):
            type(self).count += 1
            payload = json.loads(messages[1]["content"])
            if type(self).armed and type(self).count == 2:
                type(self).armed = False
                raise KeyboardInterrupt("intentional test interruption")
            events.append("ensemble" if payload.get("verifier_signals") else "baseline")
            assert set(payload) == (
                {"claim", "source", "verifier_signals"}
                if payload.get("verifier_signals")
                else {"claim", "source"}
            )
            return {"text": '{"label":"SUPPORTS","explanation":null,"evidence_ids":["source"]}'}

        def close(self):
            pass

    class Verifier:
        semantics = "Explicit synthetic worker fixture"

        def __init__(self, spec, config):
            pass

        def score(self, example, name):
            events.append("signal")
            return Signal(name=name, status="ok", score=0.7, semantics=self.semantics)

        def close(self):
            pass

    monkeypatch.setattr("factcheck.verifiers.base.make_verifier", Verifier)
    return Judge


def test_two_runs_finish_baseline_and_all_signals_before_ensemble(pilot_project, monkeypatch):
    events = []
    judge = components(events, monkeypatch)
    run = run_pilot(pilot_project, judge_factory=judge)
    assert events == ["baseline", "baseline", "signal", "signal", "ensemble", "ensemble"]
    predictions = read_jsonl(run / "predictions.jsonl")
    assert len(predictions) == 4 and {r["condition"] for r in predictions} == {"J0", "JE"}
    baseline = {r["example_id"]: r for r in predictions if r["condition"] == "J0"}
    ensemble = {r["example_id"]: r for r in predictions if r["condition"] == "JE"}
    assert all(baseline[k]["input_hash"] == ensemble[k]["input_hash"] for k in baseline)
    assert all(not r["signals"] for r in baseline.values())
    assert all(set(r["signals"]) == {"cue"} for r in ensemble.values())
    assert json.loads((run / "pilot_state.json").read_text())["phase"] == "complete"
    assert (run / "comparison.json").exists() and (run / "features_snapshot/pilot_evaluation.jsonl").exists()
    run_pilot(pilot_project, resume_run=str(run), judge_factory=judge)
    assert len(events) == 6


def test_interrupted_baseline_resumes_without_repeating_completed_cases(pilot_project, monkeypatch):
    events = []
    judge = components(events, monkeypatch, interrupt=True)
    with pytest.raises(KeyboardInterrupt):
        run_pilot(pilot_project, judge_factory=judge)
    states = list(pilot_project.path("runs").glob("*/pilot_state.json"))
    assert len(states) == 1
    run = states[0].parent
    state = json.loads(states[0].read_text())
    assert state["judge_only_run"] and state["phase"] == "judge_only"
    run_pilot(pilot_project, resume_run=str(run), judge_factory=judge)
    assert events == ["baseline", "baseline", "signal", "signal", "ensemble", "ensemble"]
    assert judge.count == 5  # Four saved outputs, plus the interrupted call.


def test_missing_legacy_worker_fails_before_loading_judge(pilot_project):
    pilot_project.verifiers["cue"] = VerifierSpec(
        backend="alignscore", options={"command": [".venvs/missing/bin/python"]}
    )

    def must_not_load(spec):
        raise AssertionError("Judge must not be loaded when required worker setup is missing")

    with pytest.raises(RuntimeError, match="setup incomplete before model loading"):
        run_pilot(pilot_project, judge_factory=must_not_load)


@pytest.mark.parametrize("interrupt_analysis", [False, True])
def test_conflict_analysis_runs_before_ensemble_and_can_be_reanalysed_without_models(
    pilot_project, monkeypatch, interrupt_analysis
):
    cfg = pilot_project
    cfg.verifiers = {
        n: VerifierSpec(backend="fixture", options={"score": score})
        for n, score in (("cue", 0.9), ("other", 0.1))
    }
    cfg.conditions["JE"] = ["cue", "other"]
    cfg.conflict_analysis = ConflictAnalysisSpec(
        enabled=True,
        support_rules={n: SupportDecisionRule(threshold=0.5, origin="fixed_test") for n in cfg.verifiers},
    )
    events = []

    class Verifier:
        semantics = "fixture"

        def __init__(self, spec, config):
            self.value = spec.options["score"]

        def score(self, example, name):
            events.append("signal")
            return Signal(name=name, status="ok", score=self.value, semantics="fixture")

        def close(self):
            pass

    class Judge:
        def __init__(self, spec):
            pass

        def generate(self, messages):
            payload = json.loads(messages[1]["content"])
            if "verifier_signals" in payload:
                checks = list(cfg.path("runs").glob("*/conflict_analysis/summary.json"))
                assert len(checks) == 1
                assert json.loads(checks[0].read_text())["judge_comparison_available"] is False
                assert set(payload) == {"claim", "source", "verifier_signals"}
                assert all(set(v) == {"score"} for v in payload["verifier_signals"].values())
                events.append("ensemble")
            else:
                events.append("baseline")
            return {"text": '{"label":"SUPPORTS","explanation":null,"evidence_ids":[]}'}

        def close(self):
            pass

    monkeypatch.setattr("factcheck.verifiers.base.make_verifier", Verifier)
    if interrupt_analysis:
        from factcheck import pilot

        original_write = pilot.write_conflict_analysis
        armed = [True]

        def interrupted_write(*args, **kwargs):
            output = original_write(*args, **kwargs)
            if armed[0]:
                armed[0] = False
                raise KeyboardInterrupt("Interrupted after saved conflict analysis")
            return output

        monkeypatch.setattr(pilot, "write_conflict_analysis", interrupted_write)
        with pytest.raises(KeyboardInterrupt):
            run_pilot(cfg, judge_factory=Judge)
        assert events == ["baseline"] * 2 + ["signal"] * 4
        state = next(cfg.path("runs").glob("*/pilot_state.json"))
        run = run_pilot(cfg, resume_run=str(state.parent), judge_factory=Judge)
    else:
        run = run_pilot(cfg, judge_factory=Judge)
    assert events == ["baseline"] * 2 + ["signal"] * 4 + ["ensemble"] * 2
    original = (run / "conflict_analysis/summary.json").read_bytes()
    summary = json.loads(original)
    assert summary["judge_comparison_available"] is True
    assert summary["overall"]["pairwise"]["cue/other"]["threshold_disagreement"]["rate"] == 1
    # Alter only analysis thresholds: immutable model outputs and original report stay intact.
    cfg.conflict_analysis.support_rules["cue"].threshold = 0.95
    output = analyze_pilot_run(cfg, run)
    assert json.loads((output / "summary.json").read_text())["overall"]["pattern_counts"] == {
        "agree_not_supported": 2
    }
    assert (run / "conflict_analysis/summary.json").read_bytes() == original
    assert len(events) == 8
    # Reanalysis must check the frozen feature receipt rather than trusting arbitrary edited scores.
    with (run / "features_snapshot/pilot_evaluation.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="features changed"):
        analyze_pilot_run(cfg, run)
