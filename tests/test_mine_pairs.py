"""Discriminative-group mining: the selection rule and the frozen ordering."""

from __future__ import annotations

from moj.data.mine_pairs import MIN_CORRECT, MIN_INCORRECT, build_group, verify

ROW = {"id": "p1", "domain": "math", "prompt": "2+2?", "answer": "4"}


def _labels(n_ok: int, n_bad: int) -> list[bool]:
    return [True] * n_ok + [False] * n_bad


def _comps(n: int) -> list[str]:
    return [f"completion {i}" for i in range(n)]


def test_keeps_mixed_group():
    g = build_group(ROW, _comps(8), _labels(4, 4))
    assert g is not None
    assert len(g["completions"]) == 8
    assert sum(g["labels"]) == 4


def test_rejects_all_correct_and_all_wrong():
    assert build_group(ROW, _comps(8), _labels(8, 0)) is None
    assert build_group(ROW, _comps(8), _labels(0, 8)) is None


def test_keeps_lopsided_but_still_discriminative_groups():
    """1-vs-7 still yields 7 ranked comparisons, so it is kept — with its balance recorded."""
    g = build_group(ROW, _comps(8), _labels(1, 7))
    assert g is not None
    assert (g["n_correct"], g["n_total"]) == (1, 8)
    assert build_group(ROW, _comps(8), _labels(7, 1)) is not None
    # exactly at threshold is kept
    n = MIN_CORRECT + MIN_INCORRECT
    assert build_group(ROW, _comps(n), _labels(MIN_CORRECT, MIN_INCORRECT)) is not None


def test_rejects_completion_label_length_mismatch():
    """A desync would silently mislabel calibration data — must fail loudly."""
    import pytest

    with pytest.raises(ValueError, match="desync"):
        build_group(ROW, _comps(8), _labels(2, 2))


def test_ordering_is_shuffled_but_deterministic_per_prompt():
    comps, labels = _comps(8), _labels(4, 4)
    a = build_group(ROW, comps, labels)
    b = build_group(ROW, comps, labels)
    assert a["completions"] == b["completions"], "same prompt must give the same order"
    assert a["labels"] == b["labels"]
    # A different prompt id gets a different permutation
    other = build_group({**ROW, "id": "p2"}, comps, labels)
    assert other["completions"] != a["completions"]


def test_labels_track_their_completions_through_the_shuffle():
    comps = [f"c{i}" for i in range(8)]
    labels = [i < 4 for i in range(8)]  # c0..c3 correct
    g = build_group(ROW, comps, labels)
    for comp, label in zip(g["completions"], g["labels"]):
        assert label == (int(comp[1:]) < 4), "shuffle desynced labels from completions"


def test_verify_math_and_code():
    assert verify(ROW, ["the answer is \\boxed{4}", "\\boxed{5}"]) == [True, False]
    code_row = {"id": "c1", "domain": "code", "prompt": "add", "tests": ["assert f(1,2)==3"]}
    good = "```python\ndef f(a,b): return a+b\n```"
    bad = "```python\ndef f(a,b): return a-b\n```"
    assert verify(code_row, [good, bad]) == [True, False]
