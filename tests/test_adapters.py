import json
from pathlib import Path

from factcheck.adapters.build import build_examples
from factcheck.adapters.halueval import load_halueval
from factcheck.adapters.ragtruth import load_ragtruth
from factcheck.adapters.scifact import load_scifact
from factcheck.adapters.wice import load_wice
from factcheck.data import validate_splits


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_wice_adapter(tmp_path):
    write_jsonl(
        tmp_path / "subclaim_dev.jsonl",
        [
            {
                "label": "supported",
                "supporting_sentences": [[0]],
                "claim": "Paris is large.",
                "evidence": ["Paris is a large city.", "France is in Europe."],
                "meta": {"id": "dev1", "claim_title": "Paris", "claim_section": "Intro."},
            }
        ],
    )
    ex = load_wice(tmp_path, variant="subclaim", splits=("dev",))
    assert len(ex) == 1
    assert ex[0].gold.label == "SUPPORTS"
    assert len(ex[0].evidence) == 2


def test_ragtruth_adapter(tmp_path):
    write_jsonl(
        tmp_path / "source_info.jsonl",
        [{"source_id": "1", "task_type": "QA", "source_info": {"ctx": "Fact A."}, "prompt": "p"}],
    )
    write_jsonl(
        tmp_path / "response.jsonl",
        [
            {
                "id": "10",
                "source_id": "1",
                "split": "test",
                "quality": "good",
                "labels": [],
                "response": "Fact A holds.",
            }
        ],
    )
    ex = load_ragtruth(tmp_path)
    assert ex[0].gold.label == "SUPPORTS"
    assert ex[0].claim == "Fact A holds."


def test_scifact_adapter(tmp_path):
    (tmp_path / "corpus.jsonl").write_text(
        json.dumps({"doc_id": 5, "abstract": "Study shows effect."}) + "\n"
        + json.dumps({"doc_id": 9, "abstract": "Background only."}) + "\n"
    )
    (tmp_path / "claims_dev.jsonl").write_text(
        json.dumps(
            {
                "id": 7,
                "claim": "The effect is real.",
                "cited_doc_ids": [5],
                "evidence": {
                    "5": [
                        {"sentences": [0], "label": "SUPPORT"},
                        {"sentences": [1], "label": "SUPPORT"},
                    ]
                },
            }
        )
        + "\n"
        + json.dumps(
            {
                "id": 8,
                "claim": "Oracle-only claim.",
                "evidence": {},
                "cited_doc_ids": [9],
            }
        )
        + "\n"
    )
    ex = load_scifact(tmp_path, splits=("dev",))
    by_id = {e.metadata["native_id"]: e for e in ex}
    assert by_id[7].gold.label == "SUPPORTS"
    assert by_id[8].gold.label == "NOT ENOUGH INFO"
    assert "oracle abstract" in by_id[8].gold.origin


def test_halueval_adapter(tmp_path):
    (tmp_path / "qa_data.json").write_text(
        json.dumps(
            [
                {
                    "knowledge": "The capital is Berlin.",
                    "question": "What is the capital?",
                    "right_answer": "Berlin.",
                    "hallucinated_answer": "Munich.",
                }
            ]
        )
    )
    ex = load_halueval(tmp_path, include_summarization=False)
    assert len(ex) == 2
    labels = {e.gold.label for e in ex}
    assert labels == {"SUPPORTS", "REFUTES"}
    validate_splits(ex)


def test_halueval_jsonl_and_summarization(tmp_path):
    (tmp_path / "qa_data.json").write_text(
        json.dumps(
            {
                "knowledge": "River flows north.",
                "right_answer": "Yes.",
                "hallucinated_answer": "No.",
            }
        )
        + "\n"
    )
    (tmp_path / "summarization_data.json").write_text(
        json.dumps(
            {
                "document": "Long article text.",
                "right_summary": "Faithful short.",
                "hallucinated_summary": "Invented short.",
            }
        )
        + "\n"
    )
    ex = load_halueval(tmp_path, seed=20261129, val_fraction=0.5)
    assert len(ex) == 4
    by_field = {e.metadata["field"]: e.gold.label for e in ex if e.metadata.get("field")}
    assert by_field["right_answer"] == "SUPPORTS"
    assert by_field["hallucinated_answer"] == "REFUTES"
    assert by_field["right_summary"] == "SUPPORTS"
    assert by_field["hallucinated_summary"] == "REFUTES"
    validate_splits(ex)


def test_build_merges_sources(tmp_path):
    vit = tmp_path / "vit.jsonl"
    vit.write_text(
        json.dumps(
            {
                "id": "VitaminC:x",
                "dataset": "VitaminC",
                "source_id": "VitaminC:p",
                "group_id": "VitaminC:page:p",
                "split": "test",
                "claim": "c",
                "evidence": [{"id": "source", "text": "e"}],
                "gold": {"label": "SUPPORTS", "origin": "t"},
                "metadata": {},
            }
        )
        + "\n"
    )
    specs = [{"type": "canonical", "path": vit.relative_to(tmp_path)}]
    built = build_examples(specs, tmp_path)
    assert len(built) == 1