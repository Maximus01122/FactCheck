import importlib.util
import sys
from pathlib import Path

import pytest

from factcheck.config import VerifierSpec
from factcheck.io import file_hash, write_json, write_jsonl
from factcheck.pilot import preflight_workers
from factcheck.schema import Evidence
from factcheck.verifiers.base import score_examples


def script_module(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_sample_is_real_and_excludes_pilot_pages(project, monkeypatch):
    script = script_module("check_readiness")
    root = project.path("artifacts/readiness")
    root.mkdir(parents=True)
    rows = []
    for label in ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO"):
        for i in range(12):
            rows.append(
                {
                    "unique_id": f"{label}_{i}",
                    "case_id": f"{label}_{i}",
                    "page": "excluded" if i < 2 else f"{label}_{i}",
                    "claim": f"Claim {i}",
                    "evidence": f"Evidence {i}",
                    "label": label,
                    "revision_type": "synthetic" if i == 2 else "real",
                }
            )
    write_jsonl(root / "dev.jsonl", rows)
    project.path("data").mkdir()
    checksum = file_hash(root / "dev.jsonl")
    write_json(
        project.path("data/readiness_source.lock.json"),
        {"url": "https://fixture.invalid/dev.jsonl", "revision": "a" * 40, "sha256": checksum},
    )
    pilot = script.vitaminc_example(rows[0])
    monkeypatch.setattr(script, "load_examples", lambda *args: [pilot])
    received = []
    monkeypatch.setattr(script, "download", lambda url, path, sha: received.append(sha))
    selected = script.sample(project, root)
    assert received == [checksum]
    assert len(selected) == len({e.group_id for e in selected}) == 10
    assert all(
        e.metadata["revision_type"] == "real"
        and e.metadata["original_split"] == "dev"
        and e.group_id != pilot.group_id
        for e in selected
    )
    assert len([e for e in selected if e.gold.label == "SUPPORTS"]) == 4
    assert [e.id for e in script.sample(project, root)] == [e.id for e in selected]


def test_entity_worker_spans_use_same_boundary_match_and_missing_rules(project, example):
    worker = project.path("entity_fixture.py")
    worker.write_text("""import json,sys
for line in sys.stdin:
    x=json.loads(line)
    result=({'fixture':True} if x['op']=='init' else {} if x['op']=='seed' else
            [] if x['text']=='Nothing.' else
            [{'text':'Ada','label':'PERSON','start':0,'end':3},
             {'text':'2020','label':'DATE','start':15,'end':19}])
    print(json.dumps({'result':result}),flush=True)
""")
    project.verifiers = {
        "entities": VerifierSpec(backend="entities", options={"command": [sys.executable, str(worker)]})
    }
    changed = example.model_copy(update={"evidence": [Evidence(id="source", text="Adams arrived in 2020.")]})
    empty = example.model_copy(update={"id": "no_entities", "claim": "Nothing."})
    results, identities = score_examples(project, [changed, empty], {}, ["entities"])
    assert results[changed.id]["entities"].score == 0.5
    assert results[empty.id]["entities"].score is None
    assert results[empty.id]["entities"].status == "missing"
    assert identities["entities"]["worker"] == {"fixture": True}


def test_model_download_avoids_duplicate_weight_formats():
    script = script_module("download_models")
    assert "pytorch_model.bin" in script.patterns("minicheck.model")["allow_patterns"]
    assert "*.safetensors" not in script.patterns("minicheck.model")["allow_patterns"]
    assert script.patterns("alignscore.model")["allow_patterns"] == ["AlignScore-large.ckpt"]
    assert "*.whl" in script.patterns("entities.model")["ignore_patterns"]


def test_missing_container_fails_preflight(project):
    project.verifiers = {
        "qa": VerifierSpec(
            backend="qafacteval", options={"command": [sys.executable], "container_image_path": "missing.sif"}
        )
    }
    with pytest.raises(RuntimeError, match="container image is missing"):
        preflight_workers(project, ["qa"])


def test_entity_worker_is_included_in_preflight(project):
    project.verifiers = {
        "entities": VerifierSpec(backend="entities", options={"command": [".venvs/missing/bin/python"]})
    }
    with pytest.raises(RuntimeError, match="worker executable is not installed"):
        preflight_workers(project, ["entities"])
