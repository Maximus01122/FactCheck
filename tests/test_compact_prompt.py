import json
from pathlib import Path

import pytest

from factcheck.config import load_config
from factcheck.prompts import prompt_messages
from factcheck.schema import Signal, UnitSignal


def test_all_panel_verifiers_expose_only_final_scores_and_configured_scales(example):
    config = load_config(Path(__file__).resolve().parents[1] / "configs/base.yaml")
    values = {
        "minicheck": 0.04,
        "alignscore": 0.06,
        "qafacteval": 2.1,
        "refchecker": 0.5,
        "entities": 0.0,
        "similarity": -0.4,
        "lynx": 1.0,
    }
    signals = {
        name: Signal(
            name=name,
            status="ok",
            score=score,
            label="INTERNAL_LABEL",
            semantics="INTERNAL_DESCRIPTION",
            summary={"count": 999},
            provenance={"raw_output": "INTERNAL_RAW"},
            elapsed_seconds=999.0,
            units=[UnitSignal(id="u", text="INTERNAL_TRIPLET", details={"triplet": ["a", "b", "c"]})],
        )
        for name, score in values.items()
    }
    before = {name: signal.model_dump() for name, signal in signals.items()}
    baseline = prompt_messages("task", example, {})
    ensemble = prompt_messages(
        "task", example, signals, config.prompt_signal_scales, config.prompt_score_normalization
    )
    assert baseline[0] == ensemble[0]
    payload = json.loads(ensemble[1]["content"])
    assert payload["claim"] == example.claim
    assert payload["source"] == [e.model_dump() for e in example.evidence]
    assert set(payload) == {"claim", "source", "verifier_signals"}
    assert set(payload["verifier_signals"]) == set(config.conditions["M1"])
    for name, score in values.items():
        assert payload["verifier_signals"][name] == {
            "score": pytest.approx(0.42) if name == "qafacteval" else score,
            "scale": config.prompt_signal_scales[name],
        }
    assert "INTERNAL_" not in ensemble[1]["content"]
    assert {name: signal.model_dump() for name, signal in signals.items()} == before
    assert "verifier_signals" not in json.loads(baseline[1]["content"])


@pytest.mark.parametrize("status", ["missing", "error"])
def test_unavailable_score_is_null_without_internal_diagnostics(example, status):
    signal = Signal(name="x", status=status, semantics="INTERNAL_DESCRIPTION", reason="INTERNAL_REASON")
    payload = json.loads(prompt_messages("task", example, {"x": signal}, {"x": "0-1"})[1]["content"])
    assert payload["verifier_signals"] == {"x": {"score": None, "scale": "0-1"}}


def test_m0_prompt_declares_three_class_labels():
    root = Path(__file__).resolve().parents[1]
    text = (root / "prompts/m0.txt").read_text()
    for term in ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO", "label", "explanation", "evidence_ids"]:
        assert term in text
    assert "NOT SUPPORTED" not in text
    assert all(
        name.lower() not in text.lower() for name in ["MiniCheck", "AlignScore", "QAFactEval", "RefChecker"]
    )


def test_m_ladder_prompts_add_only_the_intended_guidance():
    root = Path(__file__).resolve().parents[1]
    m0 = (root / "prompts/m0.txt").read_text()
    m1 = (root / "prompts/m1.txt").read_text()
    m2 = (root / "prompts/m2.txt").read_text()
    m2_err = (root / "prompts/m2_error.txt").read_text()
    assert "verifier_signals" not in m0
    assert m1.startswith(m0) and "verifier_signals" in m1[len(m0) :]
    assert m2.startswith(m1)
    assert m2_err.startswith(m2)
    signals = ("minicheck", "alignscore", "qafacteval", "refchecker", "entities", "similarity", "lynx")
    assert all(f"- {name} " in m2[len(m1) :] for name in signals)
    assert "limitations" in m2_err.lower()