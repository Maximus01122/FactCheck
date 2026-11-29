import pytest

from factcheck.metrics import metrics, paired_compare


def row(id_, gold, prediction, status="ok"):
    return {
        "example_id": id_,
        "group_id": id_,
        "dataset": "synthetic",
        "split": "pilot_evaluation",
        "condition": "J0",
        "input_hash": id_,
        "gold": {"label": gold},
        "prediction": {"label": prediction} if prediction else None,
        "status": status,
        "json_valid": status == "ok",
        "schema_valid": status == "ok",
    }


def test_invalid_predictions_remain_in_primary_denominator():
    rows = [row("a", "SUPPORTS", "SUPPORTS"), row("b", "REFUTES", None, "error")]
    result = metrics(rows)
    assert result["accuracy"] == 0.5 and result["balanced_accuracy"] == 0.5
    assert result["coverage"] == 0.5 and result["macro_f1"] == pytest.approx(1 / 3)


def test_paired_delta_and_alignment():
    left = [
        row("a", "SUPPORTS", "SUPPORTS"),
        row("b", "REFUTES", "SUPPORTS"),
    ]
    right = [
        row("a", "SUPPORTS", "SUPPORTS"),
        row("b", "REFUTES", "REFUTES"),
    ]
    result = paired_compare(left, right, samples=20, seed=4)
    assert result["differences"]["accuracy"]["right_minus_left"] == 0.5
    assert result == paired_compare(left, right, samples=20, seed=4)
    right[0]["input_hash"] = "changed"
    with pytest.raises(ValueError, match="mismatch"):
        paired_compare(left, right, samples=20)
