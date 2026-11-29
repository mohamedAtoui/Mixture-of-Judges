"""Cascade routing: escalation logic, cost accounting, and CV leakage safety."""

from __future__ import annotations

import random

import pytest

from moj.routing.cascade import (
    CascadeConfig,
    DifficultyModel,
    baselines,
    fit_cv,
    run_cascade,
    sweep_tau,
    top2_margin,
    uncertainty_signal,
)
from moj.routing.embed import Embedder

CHEAP, STRONG = "cheap", "strong"

# The two ways a cheap judge fails, which need different detectors:
#   "unsure"    -> flat scores, no gradient. Post-hoc catches this.
#   "confident" -> well-separated but inverted. Only a prompt-based model can.
LABELS = [True, True, False, False]
STRONG_SCORES = [9.0, 8.0, 2.0, 1.0]
CHEAP_GOOD = [9.0, 8.0, 2.0, 1.0]
CHEAP_UNSURE = [5.0, 5.0, 5.0, 5.0]
CHEAP_CONFIDENT_WRONG = [1.0, 2.0, 8.0, 9.0]


def make_rows(n: int = 120, seed: int = 0, kinds: tuple[str, ...] = ("easy", "confident")) -> list[dict]:
    rng = random.Random(seed)
    stems = {
        "easy": "simple addition sum",
        "unsure": "ambiguous open ended discussion",
        "confident": "tricky nonlinear integral",
    }
    cheap_by_kind = {
        "easy": CHEAP_GOOD,
        "unsure": CHEAP_UNSURE,
        "confident": CHEAP_CONFIDENT_WRONG,
    }
    rows = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        rows.append(
            {
                "id": f"r{i}",
                "domain": "math",
                "prompt": f"{stems[kind]} case {i} v{rng.randint(0, 999)}",
                "labels": list(LABELS),
                "kind": kind,
                "scores": {CHEAP: list(cheap_by_kind[kind]), STRONG: list(STRONG_SCORES)},
            }
        )
    return rows


@pytest.fixture
def embedder(tmp_path):
    return Embedder("test", backend="hashing", cache_dir=tmp_path / "e", n_features=128)


def cfg() -> CascadeConfig:
    return CascadeConfig(cheap_judge=CHEAP, strong_judge=STRONG, cheap_cost=0.01, strong_cost=0.50)


def test_uncertainty_signal_bounds():
    assert uncertainty_signal([10, 0, 0, 0]) == 0.0  # fully separated
    assert uncertainty_signal([5, 5, 5, 5]) == 1.0  # zero-gradient group
    assert uncertainty_signal([9, 8, 2, 1]) == pytest.approx(0.2)  # spread 8/10


def test_top2_margin_is_a_different_question():
    """Dispersion says 'separated'; top-2 margin says 'unsure which one wins'."""
    scores = [9, 8, 2, 1]
    assert uncertainty_signal(scores) == pytest.approx(0.2)
    assert top2_margin(scores) == pytest.approx(0.9)


def test_tau_extremes_are_pure_baselines():
    rows = make_rows()
    base = baselines(rows, cfg())
    never = run_cascade(rows, CascadeConfig(**{**cfg().__dict__, "tau": 1.01})).summary()
    always = run_cascade(rows, CascadeConfig(**{**cfg().__dict__, "tau": -0.01})).summary()
    assert never["escalation_rate"] == 0.0
    assert always["escalation_rate"] == 1.0
    assert never["auc"] == pytest.approx(base["cheap_only"]["auc"])
    assert always["auc"] == pytest.approx(base["strong_only"]["auc"])


def test_cost_accounting_includes_the_cheap_probe():
    """Escalated groups pay for both calls — that's the honest cost."""
    rows = make_rows(10)
    always = run_cascade(rows, CascadeConfig(**{**cfg().__dict__, "tau": -0.01}))
    assert always.cost == pytest.approx(10 * (0.01 + 0.50))
    never = run_cascade(rows, CascadeConfig(**{**cfg().__dict__, "tau": 1.01}))
    assert never.cost == pytest.approx(10 * 0.01)


def test_posthoc_catches_the_unsure_judge_only():
    """Flat-scoring groups get escalated; confidently-wrong ones slip through."""
    rows = make_rows(120, kinds=("easy", "unsure"))
    c = CascadeConfig(**{**cfg().__dict__, "mode": "posthoc", "tau": 0.5})
    res = run_cascade(rows, c).summary()
    base = baselines(rows, cfg())
    assert res["escalation_rate"] == pytest.approx(0.5)  # exactly the unsure half
    assert res["auc"] > base["cheap_only"]["auc"]
    assert res["cost_per_group"] < base["strong_only"]["cost_per_group"]

    # The confidently-wrong failure mode is invisible to a post-hoc signal
    confident = make_rows(120, kinds=("easy", "confident"))
    assert run_cascade(confident, c).summary()["escalation_rate"] == 0.0


def test_prehoc_learns_confidently_wrong_prompts_from_text(embedder):
    """The failure post-hoc cannot see, pre-hoc can — from the prompt alone."""
    rows = make_rows(200, kinds=("easy", "confident"))
    wrong = [r["kind"] == "confident" for r in rows]
    dm = DifficultyModel(embedder=embedder).fit([r["prompt"] for r in rows], wrong)
    probs = dm.predict([r["prompt"] for r in rows])
    hard = [p for p, w in zip(probs, wrong) if w]
    easy = [p for p, w in zip(probs, wrong) if not w]
    assert sum(hard) / len(hard) > sum(easy) / len(easy), "no separation learned"


def test_hybrid_catches_both_failure_modes(embedder):
    rows = make_rows(180, kinds=("easy", "unsure", "confident"))
    wrong = [r["kind"] == "confident" for r in rows]
    dm = DifficultyModel(embedder=embedder).fit([r["prompt"] for r in rows], wrong)
    hybrid = run_cascade(
        rows, CascadeConfig(**{**cfg().__dict__, "mode": "hybrid", "tau": 0.5}), dm
    ).summary()
    base = baselines(rows, cfg())
    # Both bad thirds escalate; the easy third does not
    assert hybrid["escalation_rate"] == pytest.approx(2 / 3, abs=0.1)
    assert hybrid["auc"] > base["cheap_only"]["auc"]
    assert hybrid["cost_per_group"] < base["strong_only"]["cost_per_group"]


def test_sweep_is_monotone_in_cost():
    rows = make_rows(120, kinds=("easy", "unsure"))
    points = sweep_tau(rows, CascadeConfig(**{**cfg().__dict__, "mode": "posthoc"}))
    costs = [p["cost_per_group"] for p in points]
    assert costs[0] >= costs[-1], "lower tau must escalate more and cost more"


def test_degenerate_difficulty_model_does_not_crash(embedder):
    """No learnable signal -> prehoc contributes nothing, never escalates."""
    rows = make_rows(20, kinds=("easy",))
    dm = DifficultyModel(embedder=embedder).fit([r["prompt"] for r in rows], [False] * 20)
    assert dm.clf is None
    out = run_cascade(rows, CascadeConfig(**{**cfg().__dict__, "mode": "prehoc"}), dm).summary()
    assert out["escalation_rate"] == 0.0


def test_cv_holds_out_and_reports(embedder):
    rows = make_rows(150, kinds=("easy", "unsure", "confident"))
    out = fit_cv(rows, CascadeConfig(**{**cfg().__dict__, "mode": "hybrid"}), n_folds=5, embedder=embedder)
    assert out["n_folds"] == 5
    assert len(out["chosen_taus"]) == 5
    assert 0.0 <= out["held_out"]["auc"] <= 1.0
    base = baselines(rows, cfg())
    # held-out cascade should beat cheap-only on this planted structure
    assert out["held_out"]["auc"] > base["cheap_only"]["auc"]


def test_rows_missing_a_judge_are_skipped_not_crashed():
    rows = make_rows(10)
    del rows[0]["scores"][STRONG]
    out = run_cascade(rows, cfg()).summary()
    assert out["n_groups"] == 9
