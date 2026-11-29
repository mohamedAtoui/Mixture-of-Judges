"""Panel metrics: does adding a trainee judge lower the co-failure ceiling?

The headline quantity is **beta**, the rate at which *every* judge in the panel
fails the same group. arXiv 2606.27288 proves any router, vote or cascade over a
panel is capped at 1 - beta, and treats beta as a property of the pool. This
module measures whether beta moves when one panel member is trained on the
other's residual.

A judge "fails" a group when its within-group AUC is <= 0.5 — it ranked a wrong
completion above a right one as often as not, which is exactly the case where a
GRPO update built on its scores points the wrong way.

Confidence intervals are Clopper-Pearson (exact binomial), matching the ceiling
paper, because beta is small (single-digit %) and normal approximations are poor
in that regime.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from moj.judges.metrics import within_group_auc

FAIL_AUC = 0.5


def _betainc_inv(a: float, b: float, p: float) -> float:
    """Inverse regularised incomplete beta via bisection (no scipy dependency)."""
    if a <= 0:
        return 0.0
    if b <= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (Numerical Recipes 6.4).

    Only converges quickly for x < (a+1)/(a+b+2); `_betainc` applies the
    symmetry transform outside that range.
    """
    tiny, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d, c = (tiny if abs(d) < tiny else d), (tiny if abs(c) < tiny else c)
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d, c = (tiny if abs(d) < tiny else d), (tiny if abs(c) < tiny else c)
        d = 1.0 / d
        step = d * c
        h *= step
        if abs(step - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial CI for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else _betainc_inv(k, n - k + 1, alpha / 2)
    hi = 1.0 if k == n else _betainc_inv(k + 1, n - k, 1 - alpha / 2)
    return (lo, hi)


def judge_fails(scores: Sequence[float], labels: Sequence[bool]) -> bool | None:
    """Did this judge fail to separate the group? None if the group is not scorable."""
    auc = within_group_auc(scores, labels)
    return None if auc is None else auc <= FAIL_AUC


def co_failure(
    rows: list[dict], judges: list[str], alpha: float = 0.05
) -> dict:
    """beta = fraction of groups where EVERY listed judge fails.

    Only groups where all judges produced a scorable verdict are counted, so
    beta is not diluted by coverage differences between arms.
    """
    n = k = 0
    for r in rows:
        verdicts = []
        for j in judges:
            s = r.get("scores", {}).get(j)
            v = judge_fails(s, r["labels"]) if s is not None else None
            if v is None:
                verdicts = []
                break
            verdicts.append(v)
        if not verdicts:
            continue
        n += 1
        k += all(verdicts)
    lo, hi = clopper_pearson(k, n, alpha)
    return {"beta": k / n if n else float("nan"), "k": k, "n": n, "ci95": [lo, hi]}


def panel_auc(rows: list[dict], judges: list[str], weights: dict[str, float] | None = None) -> dict:
    """Mean within-group AUC of the panel's aggregated score (mean of judges)."""
    weights = weights or {j: 1.0 for j in judges}
    aucs = []
    for r in rows:
        per = [(j, r.get("scores", {}).get(j)) for j in judges]
        if any(s is None for _, s in per):
            continue
        length = len(per[0][1])
        if any(len(s) != length for _, s in per):
            continue
        total_w = sum(weights[j] for j, _ in per) or 1.0
        agg = [
            sum(weights[j] * s[i] for j, s in per) / total_w for i in range(length)
        ]
        a = within_group_auc(agg, r["labels"])
        if a is not None:
            aucs.append(a)
    return {
        "auc": sum(aucs) / len(aucs) if aucs else float("nan"),
        "n_groups": len(aucs),
    }


def effective_votes(rows: list[dict], judges: list[str]) -> dict:
    """Kish effective sample size of the panel, from pairwise error correlation."""
    from moj.analysis.diagnostics import phi

    errs: dict[str, list[bool]] = {j: [] for j in judges}
    for r in rows:
        verdicts = {}
        for j in judges:
            s = r.get("scores", {}).get(j)
            v = judge_fails(s, r["labels"]) if s is not None else None
            if v is None:
                verdicts = {}
                break
            verdicts[j] = v
        if not verdicts:
            continue
        for j, v in verdicts.items():
            errs[j].append(v)

    import itertools

    pairs = [phi(errs[a], errs[b]) for a, b in itertools.combinations(judges, 2)]
    mean_phi = sum(pairs) / len(pairs) if pairs else 0.0
    k = len(judges)
    rho = max(0.0, mean_phi)
    n_eff = k / (1 + (k - 1) * rho) if k else 0.0
    return {"mean_phi": mean_phi, "n_eff": n_eff, "k": k, "n_rows": len(errs[judges[0]])}


def solo_auc(rows: list[dict], judge: str) -> dict:
    """A single judge's mean within-group AUC, for the per-arm table."""
    aucs = [
        a
        for a in (
            within_group_auc(r["scores"][judge], r["labels"])
            for r in rows
            if judge in r.get("scores", {})
        )
        if a is not None
    ]
    return {"auc": sum(aucs) / len(aucs) if aucs else float("nan"), "n_groups": len(aucs)}
