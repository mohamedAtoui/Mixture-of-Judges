from pathlib import Path

import pytest

from moj.analysis.pairwise_panel import compare, load_evidence, majority, phi


def test_majority_requires_full_panel_threshold():
    assert majority(["a", "a", "b"]) == "a"
    assert majority(["a", "a", None, None]) is None
    assert majority(["a", "a", "b", "b"]) is None
    assert majority([None, None]) is None


def test_phi_does_not_invent_zero_for_constant_errors():
    assert phi([True, False], [True, False]) == 1
    assert phi([True, False], [False, True]) == -1
    assert phi([True, True], [False, True]) is None
    with pytest.raises(ValueError):
        phi([True], [True, False])


def test_selection_is_independent_of_evaluation_labels():
    rows = [
        {"id": str(i), "expected": "a", "choices": {"one": "a", "two": "b", "three": "a"}}
        for i in range(12)
    ]
    first = compare(rows, ["one", "two", "three"], calibration_size=4, bootstrap_repetitions=100)
    changed = [
        {**row, "expected": "b" if row["id"] in first["evaluation_ids"] else row["expected"]}
        for row in rows
    ]
    second = compare(
        changed, ["one", "two", "three"], calibration_size=4, bootstrap_repetitions=100
    )
    assert first["selected_judge"] == second["selected_judge"]
    assert first["calibration_ids"] == second["calibration_ids"]
    assert set(first["calibration_ids"]).isdisjoint(first["evaluation_ids"])
    assert first["single_correct"] != second["single_correct"]


def test_saved_evidence_replays_without_new_model_calls():
    root = Path(__file__).parents[1] / "evidence/judgebench"
    rows, judges = load_evidence(root)
    result = compare(rows, judges)
    assert len(rows) == 150
    assert len(judges) == 6
    assert result["n_calibration"] == 50
    assert result["n_evaluation"] == 100
    assert result["panel_requests"] == 6 * result["single_requests"]
    assert result["measured_cost_usd"] is None
    assert len(result["error_correlation"]) == 15
    assert all(value is None or -1 <= value <= 1 for value in result["error_correlation"].values())
