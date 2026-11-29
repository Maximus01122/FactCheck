import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from factcheck.config import ConflictAnalysisSpec, VerifierSpec
from factcheck.io import file_hash, read_jsonl
from factcheck.pilot import run_pilot
from factcheck.runtime import code_identity
from test_pilot_parts import setup  # noqa: F401 - shared fixture


path = Path(__file__).resolve().parents[1] / "operations/parallel_cpu.py"
spec = importlib.util.spec_from_file_location("parallel_cpu", path)
parallel_cpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parallel_cpu)


@pytest.fixture
def running(request, monkeypatch):
    config, events, Judge = request.getfixturevalue("setup")
    config.conditions["JE"] = ["qafacteval", "entities"]
    config.verifiers = {
        "qafacteval": VerifierSpec(
            backend="qafacteval", options={"command": [sys.executable], "cuda_device": -1}
        ),
        "entities": VerifierSpec(backend="entities"),
    }
    config.conflict_analysis = ConflictAnalysisSpec()
    monkeypatch.setattr(
        parallel_cpu, "resolve_models", lambda c: {"judge": {"id": c.judge.id, "revision": c.judge.revision}}
    )

    class InterruptedJudge(Judge):
        calls = 0

        def generate(self, messages):
            type(self).calls += 1
            if type(self).calls == 2:
                raise KeyboardInterrupt("Simulated running baseline with a durable partial result")
            return super().generate(messages)

    with pytest.raises(KeyboardInterrupt):
        run_pilot(config, judge_factory=InterruptedJudge)
    run = next(config.path("runs").glob("*/pilot_state.json")).parent
    state = json.loads((run / "pilot_state.json").read_text())
    child = Path(state["judge_only_run"])
    assert not json.loads((child / "completion.json").read_text())["complete"]
    with sqlite3.connect(child / "predictions.sqlite") as db:
        assert db.execute("SELECT count(*) FROM items").fetchone()[0] == 1
    return config, events, Judge, run, child


def test_cpu_parts_run_before_j0_completion_and_original_pipeline_resumes(running):
    config, events, Judge, run, child = running
    protected = [
        run / "manifest.json",
        run / "pilot_state.json",
        child / "predictions.sqlite",
        child / "predictions.jsonl",
        child / "completion.json",
    ]
    before = {str(p): file_hash(p) for p in protected}
    source = code_identity(Path(config.project_root))["source_sha256"]
    for i in range(2):
        parallel_cpu.score_cpu_part(config, run, "qafacteval", i, 2)
    parallel_cpu.score_cpu_part(config, run, "entities")
    event_count = len(events)
    parallel_cpu.score_cpu_part(config, run, "entities")
    assert len(events) == event_count
    assert before == {str(p): file_hash(p) for p in protected}
    assert code_identity(Path(config.project_root))["source_sha256"] == source
    run_pilot(config, str(run), Judge, use_signal_parts=True)
    assert len(read_jsonl(run / "predictions.jsonl")) == 4
    assert events.count("J0") == 2 and events.count("JE") == 2
    # Later GPU-stage invocation can reuse the CPU entity part with the old scorer.
    from factcheck.pilot_parts import score_pilot_parts

    old_count = len(events)
    score_pilot_parts(config, run, ["entities"])
    assert len(events) == old_count


@pytest.mark.parametrize("damage", ["data", "code", "model"])
def test_parallel_cpu_keeps_original_identity_guards(running, damage):
    config, events, Judge, run, child = running
    if damage == "data":
        path = config.path("artifacts/data/pilot_evaluation.jsonl")
        path.write_text(path.read_text() + "\n")
    elif damage == "code":
        (config.path("src") / "version.py").write_text("changed = True\n")
    else:
        config.judge.revision = "b" * 40
    before = len(events)
    with pytest.raises(ValueError):
        parallel_cpu.score_cpu_part(config, run, "qafacteval")
    assert len(events) == before


def test_parallel_cpu_rejects_gpu_backend_and_modified_cached_part(running):
    config, events, Judge, run, child = running
    config.verifiers["qafacteval"].options["cuda_device"] = 0
    with pytest.raises(ValueError, match="CPU-only"):
        parallel_cpu.score_cpu_part(config, run, "qafacteval")
    config.verifiers["qafacteval"].options["cuda_device"] = -1
    path = parallel_cpu.score_cpu_part(config, run, "entities")
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        parallel_cpu.score_cpu_part(config, run, "entities")
