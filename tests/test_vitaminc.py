import json
from collections import Counter

import pytest

from factcheck.config import Experiment, ModelSpec
from factcheck.data import load_examples, prepare, sample_complete_cases, vitaminc_example
from factcheck.io import file_hash, write_json, write_jsonl
from factcheck.prompts import parse_judgment, prompt_messages, strict_json
from factcheck.schema import LABELS
from factcheck.training import training_examples


def native_rows():
    rows = []
    for case in range(3):
        for index, label in enumerate((LABELS[case], LABELS[(case + 1) % 3])):
            rows.append(
                {
                    "unique_id": f"case_{case}_{index}",
                    "case_id": f"case_{case}",
                    "page": f"Page {case}",
                    "wiki_revision_id": str(case),
                    "revision_type": "real",
                    "claim": f"Claim {case} {index}.",
                    "evidence": f"Source {case}.",
                    "label": label,
                    "big_bench_canary": "NEVER_IN_PROMPT",
                }
            )
    return rows


def test_group_sample_exact_seeded_and_complete():
    rows = native_rows()
    chosen = sample_complete_cases(rows, 4, 42)
    assert len(chosen) == 4
    assert chosen == sample_complete_cases(list(reversed(rows)), 4, 42)
    assert all(count == 2 for count in Counter(r["case_id"] for r in chosen).values())
    with pytest.raises(ValueError, match="without splitting"):
        sample_complete_cases(rows, 3, 42)


def test_prepare_vitaminc_only_real_test_cases(tmp_path, monkeypatch):
    import shutil

    rows = native_rows()
    rows.append(rows[0] | {"unique_id": "synthetic_1", "case_id": "synthetic", "revision_type": "synthetic"})
    raw = tmp_path / "native.jsonl"
    write_jsonl(raw, rows)
    lock = tmp_path / "source.lock.json"
    write_json(
        lock,
        {
            "repo_id": "tals/vitaminc",
            "path": "test.jsonl",
            "revision": "a" * 40,
            "url": "https://example.invalid/test.jsonl",
            "sha256": file_hash(raw),
        },
    )

    def fake_download(url, dest, sha):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw, dest)
        return dest

    monkeypatch.setattr("factcheck.data.download", fake_download)
    config = Experiment(
        project_root=str(tmp_path),
        judge=ModelSpec(id="fixture"),
        conditions={"J0": []},
        data={
            "provider": "vitaminc",
            "source_lock": str(lock),
            "source_split": "test",
            "sample_size": 6,
            "revision_types": ["real"],
            "sample_seed": 42,
        },
    )
    counts = prepare(config)
    assert counts["pilot_evaluation"]["examples"] == 6
    assert counts["train"]["examples"] == counts["validation"]["examples"] == counts["test"]["examples"] == 0
    examples = load_examples(config, "pilot_evaluation")
    assert {e.gold.label for e in examples} == set(LABELS)
    assert all(
        e.metadata["original_split"] == "test" and e.metadata["revision_type"] == "real" for e in examples
    )
    payload = json.dumps(prompt_messages("classify", examples[0], {}))
    assert "NEVER_IN_PROMPT" not in payload and "original_split" not in payload
    assert set(examples[0].judge_input()) == {"claim", "source"}
    with pytest.raises(ValueError, match="cannot be used for training"):
        training_examples(config)


@pytest.mark.parametrize("label", LABELS)
def test_original_three_labels_are_accepted(label):
    raw = json.dumps({"label": label, "explanation": None, "evidence_ids": ["source"]})
    assert parse_judgment(raw, {"source"}).label == label


@pytest.mark.parametrize(
    "raw",
    [
        '```json\n{"label":"SUPPORTS","explanation":null,"evidence_ids":[]}\n```',
        '<think>reason</think>{"label":"SUPPORTS","explanation":null,"evidence_ids":[]}',
        '{"label":"SUPPORTS","label":"REFUTES","explanation":null,"evidence_ids":[]}',
        '{"label":"SUPPORTS","explanation":NaN,"evidence_ids":[]}',
    ],
)
def test_json_is_not_repaired(raw):
    with pytest.raises(ValueError):
        strict_json(raw)


@pytest.mark.parametrize(
    "data",
    [
        {"label": "SUPPORTS"},
        {"label": "NOT_ENOUGH_INFO", "explanation": None, "evidence_ids": []},
        {"label": "SUPPORTS", "explanation": None, "evidence_ids": ["invented"]},
        {"label": "SUPPORTS", "explanation": None, "evidence_ids": [], "gold": "SUPPORTS"},
    ],
)
def test_valid_json_can_fail_output_schema(data):
    raw = json.dumps(data)
    assert strict_json(raw) == data
    with pytest.raises(ValueError):
        parse_judgment(raw, {"source"})


def test_native_example_does_not_relabel_refutes_as_nei():
    row = native_rows()[0]
    assert vitaminc_example(row | {"label": "REFUTES"}).gold.label == "REFUTES"
    assert vitaminc_example(row | {"label": "NOT ENOUGH INFO"}).gold.label == "NOT ENOUGH INFO"
