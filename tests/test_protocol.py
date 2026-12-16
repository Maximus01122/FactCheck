import json

import pytest
from pydantic import ValidationError

from factcheck.config import VerifierSpec, load_config
from factcheck.data import grouped_partition, validate_splits
from factcheck.io import digest, read_jsonl, write_jsonl
from factcheck.prompts import parse_judgment, prompt_messages
from factcheck.runtime import Store, create_run
from factcheck.schema import Signal, Split, UnitSignal
from factcheck.training import preference_pairs, training_examples
from factcheck.verifiers.base import cache_key
from factcheck.verifiers.hf import parse_triplets
from factcheck.verifiers.units import max_pair_units, windows


def test_missing_is_not_zero():
    with pytest.raises(ValidationError):
        Signal(name="x", status="missing", score=0, semantics="test")
    assert Signal(name="x", status="missing", semantics="test").score is None
    assert Signal(name="x", status="ok", score=0, semantics="test").score == 0


def test_prompt_never_contains_gold_or_native_results(example):
    example.metadata = {"human_error_explanation": "SECRET_GOLD", "native_model_prediction": "SECRET_GOLD"}
    signal = Signal(
        name="x",
        status="ok",
        score=0.5,
        semantics="a cue",
        units=[
            UnitSignal(
                id="a", text="claim", details={"window_results": "HUGE_MATRIX", "triplet": ["a", "b", "c"]}
            )
        ],
    )
    payload = json.dumps(prompt_messages("instructions", example, {"x": signal}))
    assert "SECRET_GOLD" not in payload and "sentence_labels" not in payload
    assert "HUGE_MATRIX" not in payload
    assert "triplet" not in payload and "semantics" not in payload and "summary" not in payload
    assert json.loads(prompt_messages("instructions", example, {"x": signal})[1]["content"])[
        "verifier_signals"
    ] == {"x": {"score": 0.5}}


def test_validate_splits_rejects_duplicate_ids(example):
    with pytest.raises(ValueError, match="Duplicate example IDs"):
        validate_splits([example, example.model_copy(update={"claim": "Different."})])


def test_variant_grouped_partition(example):
    from factcheck.schema import Evidence

    other = example.model_copy(
        update={"id": "other", "group_id": "other", "evidence": [Evidence(id="source", text="Other source.")]}
    )
    variants = [example, example.model_copy(update={"id": "variant"}), other]
    rows = grouped_partition(variants, 42)
    validate_splits(rows)
    assert rows[0].split == rows[1].split


def test_cache_invalidates_inputs_settings_revision(example):
    identity = {"revision": "a", "options": {"window": 120}}
    key = cache_key(example, identity)
    assert key != cache_key(example.model_copy(update={"claim": "Different claim."}), identity)
    assert key != cache_key(example, identity | {"revision": "b"})
    assert key != cache_key(example, identity | {"options": {"window": 60}})
    # Annotation changes do not change a verifier input.
    e = example.model_copy(deep=True)
    e.gold.label = "REFUTES"
    assert key == cache_key(e, identity)


def test_safe_triplet_parser_and_strict_judge():
    assert parse_triplets('("Ada", "arrived in", "2020")\n("Ada", "arrived in", "2020")') == [
        ("Ada", "arrived in", "2020")
    ]
    assert parse_triplets('(__import__("os").system("false"), "x", "y")') == []
    with pytest.raises(ValueError):
        parse_judgment('{"label":"maybe"}', {"source"})
    with pytest.raises(ValueError):
        parse_judgment('{"label":"SUPPORTS","evidence_ids":["invented"]}', {"source"})
    with pytest.raises(ValueError):
        parse_judgment('```json\n{"label":"SUPPORTS"}\n```', {"source"})
    assert (
        parse_judgment('{"label":"SUPPORTS","explanation":null,"evidence_ids":[]}', {"source"}).label
        == "SUPPORTS"
    )


def test_shared_window_coverage_and_pair_alignment(example):
    example.evidence[0].text = " ".join(f"word{x}" for x in range(500))
    contexts = windows(example, 120, 30)
    covered = set(" ".join(x["text"] for x in contexts).split())
    assert covered == set(example.evidence[0].text.split())
    values = [0.1] * len(contexts) + [0.8] * len(contexts)
    units = max_pair_units(["one", "two"], contexts, values, 0.5)
    assert [u.score for u in units] == [0.1, 0.8]
    with pytest.raises(ValueError):
        max_pair_units(["one"], contexts, [0.0])


def test_store_and_resume_detect_code_change(project):
    store = Store(project.path("cache.sqlite"))
    store.put("a", {"score": None})
    assert store.get("a") == {"score": None}
    store.close()
    run = create_run(project, "test", {"data": "a"}, {})
    assert create_run(project, "test", {"data": "a"}, {}, str(run)) == run
    project.path("src/version.py").write_text("VERSION=2\n")
    with pytest.raises(ValueError, match="Resume rejected"):
        create_run(project, "test", {"data": "a"}, {}, str(run))


def test_train_rejects_heldout_file_mislabel(project):
    from factcheck.io import file_hash, write_json

    path = project.path("artifacts/data/train.jsonl")
    rows = read_jsonl(path)
    rows[0]["split"] = "development"
    write_jsonl(path, rows)
    manifest_path = path.parent / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][path.name] = file_hash(path)
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="another split"):
        training_examples(project)


def test_preference_requires_same_prompt_and_training_input(project):
    e = training_examples(project)["train"][0]
    messages = {e.id: [{"role": "user", "content": "fixed"}]}
    base = {
        "example_id": e.id,
        "condition": "M0",
        "split": "train",
        "input_hash": digest(e.judge_input()),
        "prompt_hash": digest(messages[e.id]),
        "gold": e.gold.model_dump(mode="json"),
        "status": "ok",
    }
    good = base | {"prediction": {"label": "SUPPORTS"}, "raw_response": '{"label":"SUPPORTS"}'}
    bad = base | {
        "prediction": {"label": "REFUTES"},
        "raw_response": '{"label":"REFUTES"}',
    }
    path = project.path("samples.jsonl")
    write_jsonl(path, [good, bad])
    project.training.condition = "M0"
    project.training.preference_predictions = [str(path)]
    assert len(preference_pairs(project, [e], messages)) == 1
    bad["prompt_hash"] = "another prompt"
    write_jsonl(path, [good, bad])
    with pytest.raises(ValueError, match="same training input/prompt"):
        preference_pairs(project, [e], messages)


def test_yaml_inheritance_and_unknown_signal(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "judge:\n  id: model\nconditions:\n  M0: []\ncondition_prompts:\n  M0: prompts/m0.txt\n"
    )
    (tmp_path / "child.yaml").write_text("extends: base.yaml\nseed: 12\n")
    assert load_config(tmp_path / "child.yaml").seed == 12
    with pytest.raises(ValidationError):
        load_config(tmp_path / "child.yaml").model_copy(
            update={"verifiers": {"x": VerifierSpec(backend="x")}}
        ).__class__(judge={"id": "m"}, conditions={"invalid": ["missing"]})


def test_binary_label_mode_maps_to_internal_labels():
    from factcheck.prompts import parse_judgment

    raw = '{"label": "NOT SUPPORTED", "explanation": null, "evidence_ids": []}'
    assert parse_judgment(raw, set(), "binary_supported").label == "REFUTES"
    raw = '{"label": "SUPPORTED", "explanation": "ok", "evidence_ids": ["a"]}'
    assert parse_judgment(raw, {"a"}, "binary_supported").label == "SUPPORTS"


def test_binary_label_mode_rejects_three_class_labels():
    import pytest

    from factcheck.prompts import parse_judgment

    for label in ("SUPPORTS", "NOT ENOUGH INFO"):
        raw = '{"label": "%s", "explanation": null, "evidence_ids": []}' % label
        with pytest.raises(Exception):
            parse_judgment(raw, set(), "binary_supported")
    with pytest.raises(Exception):
        parse_judgment('{"label": "SUPPORTED", "explanation": null, "evidence_ids": []}', set())


def test_ragtruth_binary_config_loads():
    from pathlib import Path

    from factcheck.config import load_config

    cfg = load_config(Path(__file__).parents[1] / "configs" / "ragtruth_binary.yaml")
    assert cfg.label_mode == "binary_supported"
    for c in ("M0", "M1", "M2"):
        assert "binary" in cfg.condition_prompts[c] and cfg.prompt_path(c).exists()
