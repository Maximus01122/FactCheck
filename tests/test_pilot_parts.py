import json

import pytest

from factcheck.config import ConflictAnalysisSpec, SupportDecisionRule, VerifierSpec
from factcheck.data import prepare
from factcheck.io import file_hash, read_jsonl, write_json, write_jsonl
from factcheck.pilot import run_pilot
from factcheck.pilot_parts import score_pilot_parts
from factcheck.schema import Signal
from factcheck.verifiers.base import compatible_identity


@pytest.fixture
def setup(project, monkeypatch):
    rows = read_jsonl(project.path("canonical.jsonl"))
    for r in rows:
        if r["split"] == "pilot_evaluation":
            r["dataset"] = "VitaminC"
            r["metadata"] = {"original_split": "test", "revision_type": "real"}
    write_jsonl(project.path("canonical.jsonl"), rows)
    project.data.update(provider="vitaminc", sample_size=2, revision_types=["real"])
    project.conditions = {"J0": [], "JE": ["a", "b"]}
    project.verifiers = {n: VerifierSpec(backend="fixture") for n in ("a", "b")}
    project.conflict_analysis = ConflictAnalysisSpec(
        enabled=True,
        support_rules={n: SupportDecisionRule(threshold=0.5, origin="fixture") for n in ("a", "b")},
    )
    prepare(project)
    write_json(project.path("artifacts/data/pilot_manifest.json"), {"count": 2})
    events = []

    def locked(c):
        return {"judge": {"id": c.judge.id, "revision": c.judge.revision}}

    class Verifier:
        semantics = "Synthetic test fixture"

        def __init__(self, spec, config):
            pass

        def score(self, example, name):
            events.append((name, example.id))
            return Signal(name=name, status="ok", score=0.9 if name == "a" else 0.1, semantics=self.semantics)

        def close(self):
            pass

    class Judge:
        def __init__(self, spec):
            pass

        def generate(self, messages):
            events.append("JE" if "verifier_signals" in json.loads(messages[1]["content"]) else "J0")
            return {"text": '{"label":"SUPPORTS","explanation":null,"evidence_ids":[]}'}

        def close(self):
            pass

    for module in ("pilot", "pilot_parts", "evaluation"):
        monkeypatch.setattr(f"factcheck.{module}.resolve_models", locked)
    monkeypatch.setattr("factcheck.verifiers.base.make_verifier", Verifier)
    return project, events, Judge


def test_staged_pilot_joins_exact_shards_before_ensemble_and_resumes_without_inference(setup):
    config, events, Judge = setup
    callback = []
    run = run_pilot(config, judge_factory=Judge, stop_after="judge_only", on_run_created=callback.append)
    assert callback == [run] and events == ["J0", "J0"]
    score_pilot_parts(config, run, ["a"])
    for i in range(2):
        score_pilot_parts(config, run, ["b"], i, 2)
    before = list(events)
    score_pilot_parts(config, run, ["b"], 0, 2)
    assert events == before
    run_pilot(config, str(run), Judge, use_signal_parts=True)
    assert events == before + ["JE", "JE"]
    assert len(read_jsonl(run / "predictions.jsonl")) == 4
    manifest = json.loads((run / "features_snapshot/pilot_evaluation.manifest.json").read_text())
    assert len(manifest["producer_parts"]) == 3
    assert json.loads((run / "pilot_state.json").read_text())["phase"] == "complete"
    assert json.loads((run / "conflict_analysis/summary.json").read_text())["overall"]["n"] == 2


def test_missing_shard_blocks_ensemble_then_finishes_when_remaining_arrives(setup):
    config, events, Judge = setup
    run = run_pilot(config, judge_factory=Judge, stop_after="judge_only")
    score_pilot_parts(config, run, ["a"])
    score_pilot_parts(config, run, ["b"], 0, 2)
    with pytest.raises(ValueError, match="Missing verifier shards"):
        run_pilot(config, str(run), Judge, use_signal_parts=True)
    assert "JE" not in events
    score_pilot_parts(config, run, ["b"], 1, 2)
    run_pilot(config, str(run), Judge, use_signal_parts=True)
    assert events[-2:] == ["JE", "JE"]


@pytest.mark.parametrize("damage", ["checksum", "input", "identity", "duplicate_shard"])
def test_merge_rejects_changed_inputs_methods_or_duplicate_parts(setup, damage):
    config, events, Judge = setup
    run = run_pilot(config, judge_factory=Judge, stop_after="judge_only")
    score_pilot_parts(config, run, ["a", "b"])
    p = run / "signal_parts/a.1.0.manifest.json"
    receipt = json.loads(p.read_text())
    target = run / "signal_parts/a.1.0.jsonl"
    if damage == "checksum":
        target.write_text(target.read_text() + "\n")
    elif damage == "input":
        rows = read_jsonl(target)
        rows[0]["input_hash"] = "wrong"
        write_jsonl(target, rows)
        receipt["sha256"] = file_hash(target)
    elif damage == "identity":
        receipt["identity"]["seed"] += 1
    else:
        write_json(run / "signal_parts/duplicate.manifest.json", receipt)
        write_jsonl(run / "signal_parts/duplicate.jsonl", read_jsonl(target))
    write_json(p, receipt)
    with pytest.raises(ValueError):
        run_pilot(config, str(run), Judge, use_signal_parts=True)
    assert "JE" not in events


def test_hardware_transfer_preserves_software_and_method_guards():
    saved = {
        "seed": 1,
        "environment": {
            "platform": "node-a",
            "packages": {"torch": "x"},
            "torch": {"devices": [], "cuda": "v", "mps": False},
        },
    }
    current = json.loads(json.dumps(saved))
    current["environment"]["platform"] = "node-b"
    current["environment"]["torch"]["devices"] = ["A6000"]
    assert not compatible_identity(saved, current)
    assert compatible_identity(saved, current, True)
    current["environment"]["packages"]["torch"] = "changed"
    assert not compatible_identity(saved, current, True)


def test_staged_pilot_accepts_recorded_hardware_transfer_only_when_explicitly_enabled(setup):
    config, events, Judge = setup
    config.evaluation["allow_feature_hardware_transfer"] = True
    run = run_pilot(config, judge_factory=Judge, stop_after="judge_only")
    score_pilot_parts(config, run, ["a", "b"])
    for p in (run / "signal_parts").glob("*.manifest.json"):
        receipt = json.loads(p.read_text())
        receipt["identity"]["environment"]["platform"] = "other-producer-node"
        receipt["identity"]["environment"]["torch"]["devices"] = ["other-producer-GPU"]
        write_json(p, receipt)
    run_pilot(config, str(run), Judge, use_signal_parts=True)
    assert events[-2:] == ["JE", "JE"]


def test_part_rejects_changed_prepared_dataset_and_invalid_shard_index(setup):
    config, events, Judge = setup
    run = run_pilot(config, judge_factory=Judge, stop_after="judge_only")
    with pytest.raises(ValueError, match="Invalid shard"):
        score_pilot_parts(config, run, ["a"], 2, 2)
    path = config.path("artifacts/data/pilot_evaluation.jsonl")
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="[Dd]ata.*changed|Pilot inputs changed"):
        score_pilot_parts(config, run, ["a"])
