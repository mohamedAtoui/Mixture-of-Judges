"""How good is a judge — measured the way GRPO actually consumes it.

v1 scored a judge by whether its 0-10 scores, thresholded at 6, matched ground
truth on every completion. That conflates two different things: where the judge
puts its absolute scale, and whether it can *rank* a good answer above a bad one.
GRPO only ever sees reward minus the group mean, so only the ranking matters —
a judge whose scores are uniformly low but correctly ordered is a perfect reward
signal, and v1 would have marked it wrong.

So v2 measures:

- `within_group_auc`: probability the judge scores a randomly chosen correct
  completion above a randomly chosen incorrect one, within the same prompt.
  Threshold-free and scale-free, so judges that use different parts of the 0-10
  range stay comparable. 0.5 = no signal, 1.0 = perfect separation.
- `best_of_n_accuracy`: how often the judge's top-scored completion is actually
  correct. This is the quantity a reward model is used for in practice
  (rejection sampling / BoN), and it is our offline proxy for RL reward quality —
  it lets us validate the cascade before renting a GPU.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def within_group_auc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """AUC of scores vs correctness inside one group; None if the group is not mixed.

    Computed directly from pair counts (ties count a half), which is exact and
    needs no sklearn — groups here are ~8 items.
    """
    if len(scores) != len(labels):
        raise ValueError(f"{len(scores)} scores but {len(labels)} labels")
    pos = [s for s, ok in zip(scores, labels) if ok]
    neg = [s for s, ok in zip(scores, labels) if not ok]
    if not pos or not neg:
        return None  # no discriminative content
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def best_of_n_accuracy(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Is the judge's top pick correct? Ties share credit (expected value).

    Ties matter: a judge that gives everything the same score would otherwise be
    scored on argmax's arbitrary tie-break rather than on its (absent) signal.
    """
    if len(scores) != len(labels):
        raise ValueError(f"{len(scores)} scores but {len(labels)} labels")
    if not scores:
        return None
    top = max(scores)
    tied = [ok for s, ok in zip(scores, labels) if s == top]
    return sum(tied) / len(tied)


def aggregate(
    per_group: list[tuple[Sequence[float], Sequence[bool]]],
) -> dict[str, float | int]:
    """Mean AUC / BoN over groups, ignoring groups with no discriminative content."""
    aucs = [a for a in (within_group_auc(s, y) for s, y in per_group) if a is not None]
    bons = [b for b in (best_of_n_accuracy(s, y) for s, y in per_group) if b is not None]
    out: dict[str, float | int] = {"n_groups": len(aucs)}
    if aucs:
        out["auc"] = sum(aucs) / len(aucs)
        out["auc_stderr"] = _stderr(aucs)
    if bons:
        out["bon"] = sum(bons) / len(bons)
        out["bon_stderr"] = _stderr(bons)
    # A judge that never separates anything is a zero-gradient reward signal;
    # surfacing it here stops it from hiding behind a ~0.5 average AUC.
    flat = sum(1 for s, _ in per_group if len(set(s)) == 1)
    out["flat_group_rate"] = flat / len(per_group) if per_group else 0.0
    return out


def _stderr(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var / len(values))
