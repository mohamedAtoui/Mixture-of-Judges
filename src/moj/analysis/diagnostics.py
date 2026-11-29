"""Is your judge pool worth routing over? Diagnostics you can run before paying.

The v1 result was that seven frontier judges behave like far fewer independent
judges: mean pairwise error correlation phi=0.58, 73% of prompts near-unanimous,
and the majority-vote ensemble *below* the best single judge. Routing had ~1
point of headroom and the "best judge per domain" flipped between random halves
of the data — i.e. it was fitting noise.

This module packages that analysis so it can be pointed at any pool:

- `error_correlation`: pairwise phi between judges' error vectors.
- `effective_votes`: Kish effective sample size of the panel. k judges with mean
  correlation rho behave like n_eff = k / (1 + (k-1)*rho) independent votes.
  Below n_eff/k = 0.5 the panel is mostly one judge repeated.
- `split_half_stability` (gate H-A): resample the data many times and ask how
  often the argmax judge per domain is the same. Unstable argmax => a router fit
  on this data will route wrong on the next sample, whatever the headroom looks
  like in-sample.
- `routing_headroom`: domain-oracle vs best-single, with a paired bootstrap CI,
  so a positive point estimate that straddles zero is reported as such.

Usage: python -m moj.analysis.diagnostics --calibration artifacts/calibration_v2.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections.abc import Callable
from pathlib import Path

from moj.config import ARTIFACTS_DIR

# --- generic scoring over "per judge, per row" score tables -----------------
# A `table` is {judge_key: {row_id: float}} where higher is better. Building it
# from v1 binary labels or v2 AUCs is the caller's job, so the same diagnostics
# run on both pools and the comparison is apples to apples.


def phi(a: list[bool], b: list[bool]) -> float:
    """Pearson correlation of two boolean error vectors (the phi coefficient)."""
    n = len(a)
    if n == 0:
        return 0.0
    sa, sb = sum(a), sum(b)
    both = sum(x and y for x, y in zip(a, b))
    num = n * both - sa * sb
    den = math.sqrt(sa * (n - sa) * sb * (n - sb))
    return num / den if den else 0.0


def error_correlation(errors: dict[str, list[bool]]) -> dict:
    """Pairwise phi matrix + mean, over judges' per-row error indicators."""
    judges = sorted(errors)
    pairs = {}
    for a, b in itertools.combinations(judges, 2):
        pairs[f"{a} <-> {b}"] = phi(errors[a], errors[b])
    mean_phi = sum(pairs.values()) / len(pairs) if pairs else 0.0
    return {"pairwise": pairs, "mean_phi": mean_phi, "judges": judges}


def effective_votes(k: int, mean_phi: float) -> dict:
    """Kish effective sample size for k correlated voters."""
    rho = max(0.0, mean_phi)
    n_eff = k / (1 + (k - 1) * rho) if k else 0.0
    return {
        "k": k,
        "mean_phi": mean_phi,
        "n_eff": n_eff,
        "independence_ratio": n_eff / k if k else 0.0,
        # Below 0.5 the panel is mostly one judge repeated (see arXiv 2605.29800)
        "verdict": "correlated panel" if k and n_eff / k < 0.5 else "usable diversity",
    }


def split_half_stability(
    rows: list[dict],
    judges: list[str],
    score_fn: Callable[[list[dict], str], float | None],
    group_key: str = "domain",
    n_splits: int = 200,
    seed: int = 0,
) -> dict:
    """How often does the best judge per group survive a random resplit?

    This is the gate that v1 failed: the winner flipped in 2 of 3 domains, which
    means the apparent per-domain specialization was sampling noise.
    """
    rng = random.Random(seed)
    groups = sorted({r[group_key] for r in rows})
    agree: dict[str, int] = {g: 0 for g in groups}
    usable: dict[str, int] = {g: 0 for g in groups}

    for _ in range(n_splits):
        shuffled = rows[:]
        rng.shuffle(shuffled)
        half = len(shuffled) // 2
        h1, h2 = shuffled[:half], shuffled[half:]
        for g in groups:
            g1 = [r for r in h1 if r[group_key] == g]
            g2 = [r for r in h2 if r[group_key] == g]
            best1 = _argmax_judge(g1, judges, score_fn)
            best2 = _argmax_judge(g2, judges, score_fn)
            if best1 is None or best2 is None:
                continue
            usable[g] += 1
            agree[g] += int(best1 == best2)

    per_group = {
        g: (agree[g] / usable[g] if usable[g] else float("nan")) for g in groups
    }
    valid = [v for v in per_group.values() if not math.isnan(v)]
    overall = sum(valid) / len(valid) if valid else float("nan")
    return {
        "per_group": per_group,
        "overall": overall,
        "n_splits": n_splits,
        # H-A gate threshold
        "passes": overall >= 0.70,
    }


def _argmax_judge(rows, judges, score_fn) -> str | None:
    scored = {j: score_fn(rows, j) for j in judges}
    scored = {j: s for j, s in scored.items() if s is not None}
    return max(scored, key=scored.get) if scored else None


def routing_headroom(
    rows: list[dict],
    judges: list[str],
    score_fn: Callable[[list[dict], str], float | None],
    group_key: str = "domain",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Domain-oracle minus best-single, with a paired bootstrap CI.

    Note this is an OPTIMISTIC bound: the oracle picks the best judge per domain
    using the same data it is scored on. If even this bound's CI includes zero,
    routing cannot help.
    """

    def headroom(sample: list[dict]) -> float | None:
        overall = {j: score_fn(sample, j) for j in judges}
        overall = {j: s for j, s in overall.items() if s is not None}
        if not overall:
            return None
        best = max(overall.values())
        total, n = 0.0, 0
        for g in sorted({r[group_key] for r in sample}):
            sub = [r for r in sample if r[group_key] == g]
            scores = [s for s in (score_fn(sub, j) for j in judges) if s is not None]
            if not scores:
                continue
            total += max(scores) * len(sub)
            n += len(sub)
        return (total / n - best) if n else None

    point = headroom(rows)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        h = headroom(sample)
        if h is not None:
            boots.append(h)
    boots.sort()
    lo = boots[int(0.025 * len(boots))] if boots else float("nan")
    hi = boots[int(0.975 * len(boots))] if boots else float("nan")
    return {
        "headroom": point,
        "ci95": [lo, hi],
        "excludes_zero": bool(boots) and lo > 0,
        "passes": bool(boots) and lo > 0 and point is not None and point > 0.02,
    }


# --- loaders: turn v1 / v2 calibration files into the shared shapes ---------


def load_v1(path: str | Path) -> tuple[list[dict], list[str]]:
    """v1 rows: binary correctness per judge."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    judges = sorted({j for r in rows for j in r["targets"]})
    out = [
        {"id": r["id"], "domain": r["domain"], "scores": {j: float(v) for j, v in r["targets"].items()}}
        for r in rows
    ]
    return out, judges


def load_v2(path: str | Path) -> tuple[list[dict], list[str]]:
    """v2 rows: per-group AUC per judge (listwise) or 0/1 (chat pairwise)."""
    from moj.judges.metrics import within_group_auc

    with open(path) as f:
        raw = [json.loads(line) for line in f]
    judges = sorted(
        {j for r in raw for j in (r.get("scores") or r.get("correct") or {})}
    )
    rows = []
    for r in raw:
        if r["kind"] == "listwise":
            scores = {}
            for j, s in r["scores"].items():
                auc = within_group_auc(s, r["labels"])
                if auc is not None:
                    scores[j] = auc
        else:
            scores = {j: float(v) for j, v in r["correct"].items()}
        if scores:
            rows.append({"id": r["id"], "domain": r["domain"], "scores": scores})
    return rows, judges


def mean_score(rows: list[dict], judge: str) -> float | None:
    vals = [r["scores"][judge] for r in rows if judge in r["scores"]]
    return sum(vals) / len(vals) if vals else None


def errors_from_rows(rows: list[dict], judges: list[str]) -> dict[str, list[bool]]:
    """Error indicator per judge on rows where every judge has a score.

    Restricting to complete rows keeps phi comparable across pairs.
    """
    complete = [r for r in rows if all(j in r["scores"] for j in judges)]
    # For AUC-valued rows, "error" = below-chance separation on that group.
    return {j: [r["scores"][j] <= 0.5 for r in complete] for j in judges}


def analyse(rows: list[dict], judges: list[str], label: str) -> dict:
    errs = errors_from_rows(rows, judges)
    corr = error_correlation(errs)
    eff = effective_votes(len(judges), corr["mean_phi"])
    stab = split_half_stability(rows, judges, mean_score)
    head = routing_headroom(rows, judges, mean_score)

    print(f"\n=== {label}: {len(rows)} rows, {len(judges)} judges ===")
    print(f"mean pairwise phi      : {corr['mean_phi']:+.2f}")
    print(
        f"effective votes        : {eff['n_eff']:.2f} of {eff['k']} "
        f"({eff['independence_ratio']:.0%} independent) -> {eff['verdict']}"
    )
    top = sorted(corr["pairwise"].items(), key=lambda kv: -kv[1])[:3]
    for name, v in top:
        print(f"  most correlated pair : {v:+.2f}  {name}")
    print(f"split-half stability   : {stab['overall']:.0%} overall  {'PASS' if stab['passes'] else 'FAIL'}")
    for g, v in stab["per_group"].items():
        print(f"    {g:6s} {v:.0%}")
    print(
        f"routing headroom       : {head['headroom']:+.3f} "
        f"CI95 [{head['ci95'][0]:+.3f}, {head['ci95'][1]:+.3f}]  "
        f"{'PASS' if head['passes'] else 'FAIL'}"
    )
    return {
        "label": label,
        "n_rows": len(rows),
        "correlation": corr,
        "effective_votes": eff,
        "stability": stab,
        "headroom": head,
        "per_judge": {j: mean_score(rows, j) for j in judges},
    }


def main(v1_path: str | None, v2_path: str | None, out_path: Path | None = None) -> dict:
    report = {}
    if v1_path and Path(v1_path).exists():
        rows, judges = load_v1(v1_path)
        report["v1"] = analyse(rows, judges, "v1 pool (frontier generalists, binary)")
    if v2_path and Path(v2_path).exists():
        rows, judges = load_v2(v2_path)
        report["v2"] = analyse(rows, judges, "v2 pool (open-weight, discriminative AUC)")

    if "v1" in report and "v2" in report:
        a, b = report["v1"], report["v2"]
        print("\n=== v1 -> v2 ===")
        print(f"  mean phi        {a['correlation']['mean_phi']:+.2f} -> {b['correlation']['mean_phi']:+.2f}")
        print(f"  effective votes {a['effective_votes']['n_eff']:.2f} -> {b['effective_votes']['n_eff']:.2f}")
        print(f"  stability       {a['stability']['overall']:.0%} -> {b['stability']['overall']:.0%}")
        print(f"  headroom        {a['headroom']['headroom']:+.3f} -> {b['headroom']['headroom']:+.3f}")

    out_path = out_path or ARTIFACTS_DIR / "diagnostics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {out_path}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=str(ARTIFACTS_DIR / "calibration.jsonl"))
    ap.add_argument("--calibration", dest="v2", default=str(ARTIFACTS_DIR / "calibration_v2.jsonl"))
    args = ap.parse_args()
    main(args.v1, args.v2)
