"""Difficulty-aware judge cascade: pay the expensive judge only where it matters.

v1 killed the original premise — topic clusters carry no judge-ranking signal,
because frontier judges fail on the *same* prompts (phi=0.58, 22% effective
independence). But that same finding says what IS real: the dominant latent
variable is prompt difficulty, and on easy items every judge agrees, so paying
a premium judge there buys nothing.

So we route on difficulty instead of topic. Judge cheaply by default; escalate
to the strong judge only when the cheap judge is likely to be wrong. Two signals,
usable alone or together:

- pre-hoc: P(cheap judge is wrong | prompt embedding), fit on calibration data.
  Uses the prompt only, so it is invariant to the policy improving during RL.
- post-hoc: the cheap judge's own score margin within the group. Recomputed on
  live completions, so it self-adapts as the policy shifts. Costs one cheap call
  before deciding, which is the point — cheap calls are ~50x less than strong.

`tau` sets the escalation rate: 0 never escalates (pure cheap), 1 always does
(pure strong). Sweeping it traces the cost-quality frontier that is the paper's
headline figure.

Nothing here is fit on RL or test prompts, and thresholds are chosen inside
cross-validation folds — see `fit_cv`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from moj.judges.metrics import best_of_n_accuracy, within_group_auc
from moj.routing.embed import Embedder


@dataclass
class CascadeConfig:
    cheap_judge: str
    strong_judge: str
    tau: float = 0.5  # escalate when the difficulty signal exceeds this
    mode: str = "hybrid"  # prehoc | posthoc | hybrid
    posthoc_signal: str = "uncertainty"  # uncertainty | top2_margin
    # $ per judged group, measured from calibration token logs
    cheap_cost: float = 0.0
    strong_cost: float = 0.0


class DifficultyModel:
    """P(cheap judge gets this group wrong | prompt embedding)."""

    def __init__(self, embedder: Embedder | None = None, seed: int = 0):
        self.embedder = embedder or Embedder()
        self.seed = seed
        self.clf = None

    def fit(self, prompts: list[str], cheap_wrong: list[bool]) -> DifficultyModel:
        from sklearn.linear_model import LogisticRegression

        if len(set(cheap_wrong)) < 2:
            self.clf = None  # degenerate: cheap judge always right or always wrong
            return self
        x = self.embedder.encode(prompts)
        self.clf = LogisticRegression(max_iter=1000, random_state=self.seed, C=1.0)
        self.clf.fit(x, [int(v) for v in cheap_wrong])
        return self

    def predict(self, prompts: list[str]) -> np.ndarray:
        if self.clf is None:
            return np.zeros(len(prompts))
        return self.clf.predict_proba(self.embedder.encode(prompts))[:, 1]


def uncertainty_signal(scores: list[float], scale: float = 10.0) -> float:
    """Post-hoc difficulty: how little did the cheap judge separate this group?

    Measured on the raw 0-10 scale rather than relative to the group, because
    the failure we care about is the one v1 quantified: a judge that returns
    near-identical scores contributes ~zero GRPO gradient (only 53% of groups had
    any spread under the plain rubric). Wide spread => the judge committed to a
    ranking; flat => it did not, and the strong judge should decide.

    Returns [0,1], 1 = maximally undecided.

    Note this can only detect an *unsure* judge, never a confidently wrong one —
    that is what the pre-hoc prompt model is for. The two signals are
    complementary, which is why `hybrid` takes the max.
    """
    if len(scores) < 2:
        return 0.0
    spread = max(scores) - min(scores)
    return 1.0 - min(1.0, spread / scale)


def top2_margin(scores: list[float], scale: float = 10.0) -> float:
    """Alternative post-hoc signal aimed at best-of-n rather than ranking.

    Small gap between the winner and runner-up => the judge is near a coin flip
    on which completion to pick, even if it separated the group as a whole.
    """
    if len(scores) < 2:
        return 0.0
    ordered = sorted(scores, reverse=True)
    return 1.0 - min(1.0, (ordered[0] - ordered[1]) / scale)


@dataclass
class CascadeResult:
    """Per-group outcome of running the cascade."""

    escalated: list[bool] = field(default_factory=list)
    auc: list[float] = field(default_factory=list)
    bon: list[float] = field(default_factory=list)
    cost: float = 0.0

    def summary(self) -> dict:
        n = len(self.auc)
        return {
            "auc": float(np.mean(self.auc)) if n else float("nan"),
            "bon": float(np.mean(self.bon)) if self.bon else float("nan"),
            "escalation_rate": float(np.mean(self.escalated)) if self.escalated else 0.0,
            "cost": self.cost,
            "cost_per_group": self.cost / n if n else 0.0,
            "n_groups": n,
        }


def run_cascade(
    rows: list[dict],
    cfg: CascadeConfig,
    difficulty: DifficultyModel | None = None,
) -> CascadeResult:
    """Evaluate the cascade on scored calibration rows.

    Each row needs `scores` {judge: [per-completion score]} and `labels`. Because
    every judge already scored every group during calibration, we can replay any
    routing policy offline at zero cost — that is what makes the tau sweep free.
    """
    prehoc = (
        difficulty.predict([r["prompt"] for r in rows])
        if difficulty is not None and cfg.mode in ("prehoc", "hybrid")
        else np.zeros(len(rows))
    )
    res = CascadeResult()
    for i, row in enumerate(rows):
        cheap = row["scores"].get(cfg.cheap_judge)
        strong = row["scores"].get(cfg.strong_judge)
        if cheap is None or strong is None:
            continue

        post = (
            top2_margin(cheap) if cfg.posthoc_signal == "top2_margin" else uncertainty_signal(cheap)
        )
        if cfg.mode == "posthoc":
            signal = post
        elif cfg.mode == "hybrid":
            # max(): pre-hoc catches confidently-wrong, post-hoc catches unsure.
            # Neither subsumes the other, so either firing is enough to escalate.
            signal = max(prehoc[i], post)
        else:
            signal = prehoc[i]

        escalate = bool(signal >= cfg.tau)
        used = strong if escalate else cheap
        # A cascade that escalates still paid for the cheap call that told it to
        # (post-hoc/hybrid look at the cheap scores before deciding).
        res.cost += cfg.cheap_cost + (cfg.strong_cost if escalate else 0.0)
        res.escalated.append(escalate)
        auc = within_group_auc(used, row["labels"])
        if auc is not None:
            res.auc.append(auc)
        bon = best_of_n_accuracy(used, row["labels"])
        if bon is not None:
            res.bon.append(bon)
    return res


def sweep_tau(
    rows: list[dict],
    cfg: CascadeConfig,
    difficulty: DifficultyModel | None = None,
    taus: list[float] | None = None,
) -> list[dict]:
    """Cost-quality frontier: one point per escalation threshold."""
    taus = taus if taus is not None else [i / 20 for i in range(21)]
    out = []
    for tau in taus:
        res = run_cascade(rows, CascadeConfig(**{**cfg.__dict__, "tau": tau}), difficulty)
        out.append({"tau": tau, **res.summary()})
    return out


def fit_cv(
    rows: list[dict],
    cfg: CascadeConfig,
    n_folds: int = 5,
    seed: int = 0,
    embedder: Embedder | None = None,
) -> dict:
    """Nested CV: the difficulty model and tau are chosen on train folds only.

    Prompt ids never cross folds, so a threshold tuned on a prompt is never
    scored on that same prompt — the leakage that would otherwise inflate the
    frontier.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    folds = np.array_split(idx, n_folds)

    held_out, chosen_taus = [], []
    for f in range(n_folds):
        test_idx = set(folds[f].tolist())
        train = [rows[i] for i in range(len(rows)) if i not in test_idx]
        test = [rows[i] for i in sorted(test_idx)]
        if not train or not test:
            continue

        cheap_wrong = [
            (within_group_auc(r["scores"][cfg.cheap_judge], r["labels"]) or 0.5) <= 0.5
            for r in train
            if cfg.cheap_judge in r["scores"]
        ]
        prompts = [r["prompt"] for r in train if cfg.cheap_judge in r["scores"]]
        dm = DifficultyModel(embedder=embedder, seed=seed).fit(prompts, cheap_wrong)

        # pick tau on TRAIN: cheapest threshold within 1pt of the train-best AUC
        train_sweep = sweep_tau(train, cfg, dm)
        best_auc = max(p["auc"] for p in train_sweep)
        affordable = [p for p in train_sweep if p["auc"] >= best_auc - 0.01]
        tau = min(affordable, key=lambda p: p["cost_per_group"])["tau"]
        chosen_taus.append(tau)

        res = run_cascade(test, CascadeConfig(**{**cfg.__dict__, "tau": tau}), dm)
        held_out.append(res.summary())

    def avg(field_name: str) -> float:
        vals = [h[field_name] for h in held_out if h[field_name] == h[field_name]]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "held_out": {
            "auc": avg("auc"),
            "bon": avg("bon"),
            "escalation_rate": avg("escalation_rate"),
            "cost_per_group": avg("cost_per_group"),
        },
        "chosen_taus": chosen_taus,
        "n_folds": len(held_out),
    }


def baselines(rows: list[dict], cfg: CascadeConfig) -> dict:
    """Flat-cheap and flat-strong references on the same rows."""
    out = {}
    for name, judge, cost in (
        ("cheap_only", cfg.cheap_judge, cfg.cheap_cost),
        ("strong_only", cfg.strong_judge, cfg.strong_cost),
    ):
        aucs, bons = [], []
        for r in rows:
            s = r["scores"].get(judge)
            if s is None:
                continue
            a = within_group_auc(s, r["labels"])
            b = best_of_n_accuracy(s, r["labels"])
            if a is not None:
                aucs.append(a)
            if b is not None:
                bons.append(b)
        out[name] = {
            "auc": float(np.mean(aucs)) if aucs else float("nan"),
            "bon": float(np.mean(bons)) if bons else float("nan"),
            "cost_per_group": cost,
            "n_groups": len(aucs),
        }
    return out


def save(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path
