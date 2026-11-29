"""Paired comparison of RL arms — the stats the conclusions rest on."""

from __future__ import annotations

import pytest

from moj.analysis.compare_arms import mcnemar, min_detectable_effect, paired_mde


def arm(pattern: list[bool], prefix: str = "p") -> dict[str, bool]:
    return {f"{prefix}{i}": v for i, v in enumerate(pattern)}


def test_identical_arms_have_no_information():
    a = arm([True, False] * 50)
    res = mcnemar(a, a)
    assert (res["b01"], res["b10"]) == (0, 0)
    assert res["p_value"] == 1.0


def test_one_sided_improvement_is_significant():
    a = arm([False] * 100)
    b = arm([True] * 30 + [False] * 70)  # b fixes 30, breaks none
    res = mcnemar(a, b)
    assert res["b01"] == 30 and res["b10"] == 0
    assert res["p_value"] < 0.001


def test_symmetric_disagreement_is_not_significant():
    """Arms that differ on many prompts but net to zero must not look better."""
    a = arm([True] * 25 + [False] * 25 + [True] * 50)
    b = arm([False] * 25 + [True] * 25 + [True] * 50)
    res = mcnemar(a, b)
    assert res["b01"] == res["b10"] == 25
    # Perfectly symmetric: nowhere near significance. (Not ~1.0 — the continuity
    # correction subtracts 1 from |b01-b10| before squaring.)
    assert res["p_value"] > 0.5


def test_only_shared_prompts_are_compared():
    a = {"p1": True, "p2": False, "p3": True}
    b = {"p2": True, "p3": True, "p4": False}
    res = mcnemar(a, b)
    assert res["n"] == 2, "must compare only p2 and p3"


def test_small_discordance_flagged_as_approximate():
    a = arm([True] * 100)
    b = dict(a)
    b["p0"] = False
    assert mcnemar(a, b)["approximate"] is True


def test_paired_mde_is_tighter_than_unpaired_when_arms_agree():
    """Correlated arms resolve smaller gaps than an unpaired test on the same n."""
    n = 600
    assert paired_mde(n, 60) < min_detectable_effect(n)


def test_paired_mde_grows_with_disagreement():
    assert paired_mde(600, 200) > paired_mde(600, 50)


def test_paired_mde_undefined_without_disagreement():
    import math

    assert math.isnan(paired_mde(600, 0))


@pytest.mark.parametrize("n,disc", [(600, 60), (270, 40)])
def test_paired_mde_matches_hand_calculation(n, disc):
    import math

    assert paired_mde(n, disc) == pytest.approx(1.96 * math.sqrt(disc) / n)
