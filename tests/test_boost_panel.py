"""Panel metrics for the boosted-judges experiment: beta, CIs, aggregation."""

from __future__ import annotations

import pytest

from moj.boost.panel import (
    clopper_pearson,
    co_failure,
    effective_votes,
    judge_fails,
    panel_auc,
    solo_auc,
)

LABELS = [True, True, False, False]
GOOD = [9.0, 8.0, 2.0, 1.0]  # ranks correct above incorrect
BAD = [1.0, 2.0, 8.0, 9.0]  # inverted
FLAT = [5.0, 5.0, 5.0, 5.0]  # no separation -> AUC 0.5 -> counts as failure


def row(rid: str, **scores) -> dict:
    return {"id": rid, "labels": list(LABELS), "scores": {k: list(v) for k, v in scores.items()}}


@pytest.mark.parametrize(
    "k,n,expected",
    [
        (0, 100, (0.0, 0.03621)),
        (5, 100, (0.01642, 0.11282)),
        (50, 100, (0.39833, 0.60167)),
        (100, 100, (0.96369, 1.0)),
    ],
)
def test_clopper_pearson_matches_reference(k, n, expected):
    lo, hi = clopper_pearson(k, n)
    assert lo == pytest.approx(expected[0], abs=2e-3)
    assert hi == pytest.approx(expected[1], abs=2e-3)


def test_clopper_pearson_undefined_for_empty_sample():
    import math

    lo, hi = clopper_pearson(0, 0)
    assert math.isnan(lo) and math.isnan(hi)


def test_judge_fails_treats_chance_as_failure():
    """AUC exactly 0.5 is a failure: a coin-flip judge misdirects GRPO updates."""
    assert judge_fails(GOOD, LABELS) is False
    assert judge_fails(BAD, LABELS) is True
    assert judge_fails(FLAT, LABELS) is True
    assert judge_fails([9, 8], [True, True]) is None  # not scorable


def test_beta_counts_only_groups_where_all_judges_fail():
    rows = [
        row("a", p=BAD, t=BAD),  # both fail -> counted
        row("b", p=BAD, t=GOOD),  # trainee saves it -> not counted
        row("c", p=GOOD, t=BAD),
        row("d", p=GOOD, t=GOOD),
    ]
    out = co_failure(rows, ["p", "t"])
    assert (out["k"], out["n"]) == (1, 4)
    assert out["beta"] == 0.25
    assert out["ci95"][0] < 0.25 < out["ci95"][1]


def test_beta_of_single_judge_equals_its_failure_rate():
    rows = [row("a", p=BAD), row("b", p=GOOD), row("c", p=GOOD), row("d", p=GOOD)]
    assert co_failure(rows, ["p"])["beta"] == 0.25


def test_beta_ignores_groups_with_missing_scores():
    """A judge that didn't answer must not silently lower beta."""
    rows = [row("a", p=BAD, t=BAD), row("b", p=BAD)]  # b has no trainee score
    out = co_failure(rows, ["p", "t"])
    assert out["n"] == 1, "group without full coverage must be excluded"


def test_complementary_trainee_lowers_beta_vs_redundant_one():
    """The experiment's core comparison, on synthetic data."""
    partner_fails = [row(f"f{i}", p=BAD) for i in range(10)]
    partner_ok = [row(f"o{i}", p=GOOD) for i in range(90)]

    complementary = []
    for r in partner_fails + partner_ok:
        r = {**r, "scores": dict(r["scores"])}
        r["scores"]["t"] = GOOD if r["id"].startswith("f") else FLAT
        complementary.append(r)
    redundant = []
    for r in partner_fails + partner_ok:
        r = {**r, "scores": dict(r["scores"])}
        r["scores"]["t"] = BAD if r["id"].startswith("f") else GOOD
        redundant.append(r)

    b_comp = co_failure(complementary, ["p", "t"])
    b_red = co_failure(redundant, ["p", "t"])
    assert b_comp["beta"] == 0.0
    assert b_red["beta"] == pytest.approx(0.10)
    assert b_comp["ci95"][1] < b_red["ci95"][1]


def test_panel_auc_averages_scores_not_verdicts():
    """Two judges that each half-separate should aggregate to full separation."""
    rows = [row("a", p=[9, 5, 5, 1], t=[5, 9, 1, 5])]
    assert panel_auc(rows, ["p", "t"])["auc"] == 1.0


def test_panel_auc_skips_length_mismatch():
    rows = [row("a", p=GOOD, t=[9, 8, 2])]
    assert panel_auc(rows, ["p", "t"])["n_groups"] == 0


def test_effective_votes_drops_with_correlation():
    same = [row(f"s{i}", p=BAD if i % 2 else GOOD, t=BAD if i % 2 else GOOD) for i in range(40)]
    anti = [row(f"a{i}", p=BAD if i % 2 else GOOD, t=GOOD if i % 2 else BAD) for i in range(40)]
    ev_same = effective_votes(same, ["p", "t"])
    ev_anti = effective_votes(anti, ["p", "t"])
    assert ev_same["mean_phi"] > 0.9 and ev_same["n_eff"] < 1.2
    assert ev_anti["mean_phi"] < 0 and ev_anti["n_eff"] == pytest.approx(2.0)


def test_solo_auc():
    rows = [row("a", p=GOOD), row("b", p=BAD)]
    assert solo_auc(rows, "p")["auc"] == pytest.approx(0.5)
    assert solo_auc(rows, "p")["n_groups"] == 2
