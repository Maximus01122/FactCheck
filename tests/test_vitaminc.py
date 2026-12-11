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


def test_prepare_requires_custom_jsonl(tmp_path):
    config = Experiment(
        project_root=str(tmp_path),
        judge=ModelSpec(id="fixture"),
        conditions={"M0": []},
        condition_prompts={"M0": "prompts/m0.txt"},
        data={},
    )
    with pytest.raises(ValueError, match="custom_jsonl"):
        prepare(config)


def test_prepare_partitions_custom_jsonl(tmp_path, example):
    from factcheck.schema import Split

    canonical = tmp_path / "canonical.jsonl"
    rows = [example.model_copy(update={"id": "dev", "split": Split.DEVELOPMENT})]
    write_jsonl(canonical, rows)
    config = Experiment(
        project_root=str(tmp_path),
        judge=ModelSpec(id="fixture"),
        conditions={"M0": []},
        condition_prompts={"M0": "prompts/m0.txt"},
        data={"custom_jsonl": str(canonical)},
    )
    counts = prepare(config)
    assert counts["development"]["examples"] == 1
    examples = load_examples(config, "development")
    payload = json.dumps(prompt_messages("classify", examples[0], {}))
    assert "original_split" not in payload
    assert set(examples[0].judge_input()) == {"claim", "source"}
    with pytest.raises(ValueError, match="training/validation"):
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
