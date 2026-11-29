"""Within-group AUC and best-of-n — the two v2 judge-quality measurements."""

from __future__ import annotations

import pytest

from moj.judges.metrics import aggregate, best_of_n_accuracy, within_group_auc


def test_auc_perfect_and_inverted_separation():
    # correct completions all scored above incorrect ones
    assert within_group_auc([9, 8, 3, 2], [True, True, False, False]) == 1.0
    # exactly backwards
    assert within_group_auc([2, 3, 8, 9], [True, True, False, False]) == 0.0


def test_auc_is_scale_free():
    """A judge using 0-3 and one using 7-10 must score identically if order matches."""
    low = within_group_auc([3, 2, 1, 0], [True, True, False, False])
    high = within_group_auc([10, 9, 8, 7], [True, True, False, False])
    assert low == high == 1.0


def test_auc_ties_count_half():
    # one correct and one incorrect tied at 5 -> 0.5 for that pair
    assert within_group_auc([5, 5], [True, False]) == 0.5
    # all identical -> no signal
    assert within_group_auc([7, 7, 7, 7], [True, True, False, False]) == 0.5


def test_auc_needs_a_mixed_group():
    assert within_group_auc([9, 8], [True, True]) is None
    assert within_group_auc([1, 2], [False, False]) is None


def test_auc_hand_computed_case():
    # correct = {9, 4}, incorrect = {6, 1}
    # pairs: 9>6 win, 9>1 win, 4<6 loss, 4>1 win  ->  3/4
    assert within_group_auc([9, 4, 6, 1], [True, True, False, False]) == 0.75


def test_best_of_n_picks_top_score():
    assert best_of_n_accuracy([9, 3, 2], [True, False, False]) == 1.0
    assert best_of_n_accuracy([3, 9, 2], [True, False, False]) == 0.0


def test_best_of_n_ties_share_credit():
    # top score shared by one correct and one incorrect -> 0.5 expected
    assert best_of_n_accuracy([9, 9, 1], [True, False, False]) == 0.5
    # a judge with no signal at all gets the base rate, not a lucky argmax
    assert best_of_n_accuracy([5, 5, 5, 5], [True, False, False, False]) == 0.25


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        within_group_auc([1, 2, 3], [True, False])
    with pytest.raises(ValueError):
        best_of_n_accuracy([1, 2, 3], [True, False])


def test_aggregate_reports_flat_groups():
    groups = [
        ([9, 8, 2, 1], [True, True, False, False]),  # perfect
        ([5, 5, 5, 5], [True, True, False, False]),  # zero-gradient
    ]
    out = aggregate(groups)
    assert out["n_groups"] == 2
    assert out["auc"] == pytest.approx(0.75)  # (1.0 + 0.5) / 2
    assert out["flat_group_rate"] == 0.5


def test_aggregate_skips_non_discriminative_groups():
    groups = [
        ([9, 8, 2, 1], [True, True, False, False]),
        ([9, 8, 7, 6], [True, True, True, True]),  # no negatives -> skipped for AUC
    ]
    out = aggregate(groups)
    assert out["n_groups"] == 1
    assert out["auc"] == 1.0
