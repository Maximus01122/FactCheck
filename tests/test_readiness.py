import importlib.util
import sys
from pathlib import Path

import pytest

from factcheck.config import ConflictAnalysisSpec, SupportDecisionRule, VerifierSpec
from factcheck.io import file_hash, read_jsonl, write_json, write_jsonl
from factcheck.runtime import preflight_workers
from factcheck.schema import Evidence, Signal
from factcheck.verifiers.base import score_examples


def script_module(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_sample_is_real_vitaminc_dev(project, monkeypatch):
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
                    "page": f"{label}_{i}",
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
    received = []
    monkeypatch.setattr(script, "download", lambda url, path, sha: received.append(sha))
    selected = script.sample(project, root)
    assert received == [checksum]
    assert len(selected) == len({e.group_id for e in selected}) == 10
    assert all(
        e.metadata["revision_type"] == "real"
        and e.metadata["original_split"] == "dev"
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
    bespoke = script.patterns("minicheck.model", "bespokelabs/Bespoke-MiniCheck-7B")["allow_patterns"]
    assert "*.safetensors" in bespoke and "*.py" in bespoke and "*.model" in bespoke
    assert "pytorch_model.bin" not in bespoke
    legacy = script.patterns("minicheck.model", "lytang/MiniCheck-Flan-T5-Large")["allow_patterns"]
    assert "pytorch_model.bin" in legacy and "*.safetensors" not in legacy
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


def test_saved_readiness_conflicts_preserve_invalid_judge_output_without_loading_models(project, example):
    script = script_module("check_readiness")
    project.conditions = {"M0": [], "M2": ["a", "b"]}
    project.condition_prompts = {"M0": "prompts/m0.txt", "M2": "prompts/m2.txt"}
    project.verifiers = {n: VerifierSpec(backend="fixture") for n in ("a", "b")}
    project.conflict_analysis = ConflictAnalysisSpec(
        enabled=True,
        support_rules={n: SupportDecisionRule(threshold=0.5, origin="fixture") for n in ("a", "b")},
    )
    root = project.path("artifacts/saved_readiness")
    root.mkdir(parents=True)
    write_jsonl(root / "examples.jsonl", [example])
    signals = {
        n: Signal(name=n, status="ok", score=value, semantics="fixture")
        for n, value in (("a", 0.9), ("b", 0.1))
    }
    for name, signal in signals.items():
        path = root / f"{name}.signals.jsonl"
        write_jsonl(path, [{"example_id": example.id, "signal": signal.model_dump()}])
        write_json(
            root / f"{name}.report.json",
            {
                "status": "passed",
                "signals_sha256": file_hash(path),
                "sample_sha256": file_hash(root / "examples.jsonl"),
            },
        )
    for condition, text in (
        ("M0", '{"label":"SUPPORTS","explanation":null,"evidence_ids":[]}'),
        ("M2", '{"label":'),
    ):
        messages = script.prompt_messages(
            project.prompt_path(condition).read_text(),
            example,
            signals if condition == "M2" else {},
            {},
            {},
        )
        write_jsonl(
            root / f"judge_{condition}.jsonl",
            [
                {
                    "example_id": example.id,
                    "condition": condition,
                    "messages": messages,
                    "raw": {"text": text, "truncated": condition == "M2"},
                }
            ],
        )
    output = script.analyze_saved_conflicts(project, root, [example])
    rows = read_jsonl(output / "examples.jsonl")
    assert rows[0]["pattern"] == "disagreement"
    assert rows[0]["judge"]["transition"] == "harmed"
    assert rows[0]["judge"]["right"]["status"] == "error"
    with (root / "a.signals.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="report/file mismatch"):
        script.analyze_saved_conflicts(project, root, [example])
