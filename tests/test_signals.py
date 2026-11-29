import sys
import sqlite3

import pytest

from factcheck.config import ScoreNormalization, VerifierSpec
from factcheck.schema import Signal
from factcheck.runtime import Store
from factcheck.verifiers.base import load_features, save_features, score_examples


def test_interrupted_transaction_keeps_committed_results(project):
    path = project.path("results.sqlite")
    first = Store(path)
    first.put("done", {"score": 0.0})
    first.db.execute("BEGIN")
    first.db.execute("UPDATE items SET payload=? WHERE key=?", ('{"score":1.0}', "done"))
    first.db.execute("INSERT INTO items VALUES (?,?)", ("unfinished", '{"score":0.9}'))
    # Closing an interrupted writer must roll back its entire unfinished transaction.
    first.close()
    second = Store(path)
    try:
        assert second.get("done") == {"score": 0.0}
        assert second.get("unfinished") is None
        reader = sqlite3.connect(path)
        try:
            assert (
                reader.execute("SELECT payload FROM items WHERE key='done'").fetchone()[0] == '{"score":0.0}'
            )
        finally:
            reader.close()
    finally:
        second.close()


def test_persistent_signal_cache_and_stale_feature_guard(project, example, monkeypatch):
    class Cue:
        calls = 0
        semantics = "synthetic contract fixture"

        def __init__(self, spec, config):
            pass

        def score(self, e, name):
            type(self).calls += 1
            return Signal(name=name, status="ok", score=0.7, semantics=self.semantics)

        def close(self):
            pass

    monkeypatch.setattr("factcheck.verifiers.base.make_verifier", Cue)
    project.verifiers = {"cue": VerifierSpec(backend="fixture")}
    features, identity = score_examples(project, [example], {}, ["cue"])
    score_examples(project, [example], {}, ["cue"])
    assert Cue.calls == 1
    save_features(project, "pilot_evaluation", [example], features, identity)
    # Changing the judge does not require computing the same verifiers again.
    project.judge = project.judge.model_copy(update={"revision": "b" * 40})
    saved, _ = load_features(project, "pilot_evaluation", [example], {}, ["cue"])
    assert saved[example.id]["cue"].score == 0.7
    project.prompt_signal_scales = {"cue": "0-1; higher=better"}
    score_examples(project, [example], {}, ["cue"])
    assert Cue.calls == 1  # Display-only scale settings must not invalidate expensive verifier scores.
    project.prompt_score_normalization = {"cue": ScoreNormalization(input_min=0, input_max=5)}
    score_examples(project, [example], {}, ["cue"])
    assert Cue.calls == 1
    changed_units = example.model_copy(update={"sentences": ["Ada arrived", "in 2020."]})
    with pytest.raises(ValueError, match="Stale feature input"):
        load_features(project, "pilot_evaluation", [changed_units], {}, ["cue"])
    project.verifiers["cue"].options["threshold"] = 0.6
    with pytest.raises(ValueError, match="Stale"):
        load_features(project, "pilot_evaluation", [example], {}, ["cue"])
    score_examples(project, [example], {}, ["cue"])
    assert Cue.calls == 2
    score_examples(project, [example.model_copy(update={"claim": "A changed claim."})], {}, ["cue"])
    assert Cue.calls == 3


def test_signal_error_is_explicit_and_retried(project, example, monkeypatch):
    class Failed:
        calls = 0
        semantics = "fixture"

        def __init__(self, spec, config):
            pass

        def score(self, e, name):
            type(self).calls += 1
            raise RuntimeError("transient fixture failure")

        def close(self):
            pass

    monkeypatch.setattr("factcheck.verifiers.base.make_verifier", Failed)
    project.verifiers = {"cue": VerifierSpec(backend="fixture")}
    with pytest.raises(RuntimeError, match="failed"):
        score_examples(project, [example], {}, ["cue"])
    assert list(project.path("artifacts/signal_errors").glob("*.json"))
    project.evaluation["allow_signal_errors"] = True
    features, _ = score_examples(project, [example], {}, ["cue"])
    assert features[example.id]["cue"].score is None
    assert features[example.id]["cue"].status == "error" and Failed.calls == 2


def test_external_worker_contract_and_shared_aggregation(project, example):
    # Contract test only: this tiny worker stands in for the isolated legacy process.
    path = project.path("worker_fixture.py")
    path.write_text("""import json,sys
for line in sys.stdin:
    x=json.loads(line)
    result=({'fixture':True} if x['op']=='init' else {} if x['op']=='seed'
            else [.8 for _ in x['claims']])
    print(json.dumps({'result':result}),flush=True)
""")
    project.verifiers = {
        "alignscore": VerifierSpec(backend="alignscore", options={"command": [sys.executable, str(path)]})
    }
    features, identities = score_examples(project, [example], {}, ["alignscore"])
    signal = features[example.id]["alignscore"]
    assert signal.score == 0.8 and len(signal.units) == 1
    assert identities["alignscore"]["worker"] == {"fixture": True}


def test_staged_main_library_does_not_enter_legacy_worker(project, monkeypatch):
    from factcheck.verifiers.external import Worker

    path = project.path("isolated_worker_fixture.py")
    path.write_text("""import json,os,sys
for line in sys.stdin:
    json.loads(line)
    print(json.dumps({'result': {'pythonpath': os.environ.get('PYTHONPATH'),
                                 'bundle': os.environ.get('FACTCHECK_IMPORT_BUNDLE_SHA256')}}), flush=True)
""")
    monkeypatch.setenv("FACTCHECK_IMPORT_DIR", "/fixture/staged")
    monkeypatch.setenv("FACTCHECK_IMPORT_BUNDLE_SHA256", "a" * 64)
    monkeypatch.setenv("FACTCHECK_ORIGINAL_PYTHONPATH", "/fixture/original")
    monkeypatch.setenv("PYTHONPATH", "/fixture/staged:/fixture/original")
    spec = VerifierSpec(backend="alignscore", options={"command": [sys.executable, str(path)]})
    worker = Worker(spec, project)
    try:
        assert worker.identity == {"pythonpath": "/fixture/original", "bundle": None}
    finally:
        worker.close()
