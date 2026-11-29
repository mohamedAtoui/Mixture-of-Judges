"""Evaluate the pre-registered gates on the panel report — no post-hoc goalposts.

Gates were fixed before the data existed (see the plan file):

  primary   beta(partner + residual-arm) < beta(partner + uniform-arm), with
            non-overlapping Clopper-Pearson 95% CIs, on in-distribution evals.
  quality   panel AUC of the residual arm >= 0.934 — the best single judge we
            measured in v2 — at <= 1/10 of its per-call cost.
  secondary phi(residual arm, partner) < phi(untrained base, partner), i.e. the
            training actually decorrelated the pair.
  ood       the residual arm must not DEGRADE the panel relative to the
            untrained base on out-of-distribution sets (different domain,
            different policy). This is the fine-tuned-judge failure mode
            (arXiv 2403.02839) and we pre-committed to reporting it.

A failed primary gate is a publishable result ("error correlation resists
targeted training"), so this module prints the verdict either way rather than
searching for a framing that passes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from moj.config import ARTIFACTS_DIR

BEST_SINGLE_AUC = 0.934  # qwen3.6-35b-a3b, measured in v2 calibration
BEST_SINGLE_COST = 0.00394  # $/call, measured
IN_DIST = ("residual_eval", "pass_eval")


def _get(report: dict, arm: str) -> dict | None:
    return next((r for r in report if r["arm"] == arm), None)


def _pooled_beta(entry: dict, sets: tuple[str, ...], key: str = "beta_panel") -> dict:
    """Beta over the union of the in-distribution sets, with an exact CI.

    Prefers the report's precomputed pooled block; falls back to summing k and n
    across sets (identical arithmetic) for older reports.
    """
    from moj.boost.panel import clopper_pearson

    pooled = entry.get("pooled", {}).get("in_dist")
    if pooled and key in pooled:
        return pooled[key]
    k = sum(entry["sets"][s][key]["k"] for s in sets if s in entry["sets"])
    n = sum(entry["sets"][s][key]["n"] for s in sets if s in entry["sets"])
    lo, hi = clopper_pearson(k, n)
    return {"beta": k / n if n else float("nan"), "k": k, "n": n, "ci95": [lo, hi]}


def _pooled_auc(entry: dict, sets: tuple[str, ...], field: str = "panel_auc") -> float:
    num = den = 0.0
    for s in sets:
        if s not in entry["sets"]:
            continue
        block = entry["sets"][s][field]
        n = block.get("n_groups", 0)
        if n and block["auc"] == block["auc"]:
            num += block["auc"] * n
            den += n
    return num / den if den else float("nan")


def evaluate(
    report_path: str | Path,
    residual_arm: str = "residual",
    uniform_arm: str = "uniform",
    base_arm: str = "base",
    trainee_cost: float = 0.0,
) -> dict:
    report = json.loads(Path(report_path).read_text())
    res, uni, base = (_get(report, a) for a in (residual_arm, uniform_arm, base_arm))
    if res is None:
        raise SystemExit(f"no arm named {residual_arm!r} in {report_path}")

    out: dict = {}

    # --- primary: did beta move, beyond the uniform control? ---
    b_res = _pooled_beta(res, IN_DIST)
    out["beta_residual"] = b_res
    if uni is not None:
        b_uni = _pooled_beta(uni, IN_DIST)
        out["beta_uniform"] = b_uni
        out["primary"] = {
            "delta": b_res["beta"] - b_uni["beta"],
            "cis_disjoint": b_res["ci95"][1] < b_uni["ci95"][0],
            "passes": b_res["beta"] < b_uni["beta"] and b_res["ci95"][1] < b_uni["ci95"][0],
        }
    if base is not None:
        out["beta_base"] = _pooled_beta(base, IN_DIST)
    # Partner alone is identical across arms; report it once as the starting point
    out["beta_partner_alone"] = {
        s: res["sets"][s]["beta_partner_alone"] for s in IN_DIST if s in res["sets"]
    }

    # --- quality: is the panel at least as good as the best single judge, cheaper? ---
    panel = _pooled_auc(res, IN_DIST)
    partner_cost = 0.00023  # gpt-oss-120b, measured
    cost = partner_cost + trainee_cost
    out["quality"] = {
        "panel_auc": panel,
        "target_auc": BEST_SINGLE_AUC,
        "panel_cost_per_call": cost,
        "cost_ratio_vs_best": cost / BEST_SINGLE_COST,
        "passes": panel >= BEST_SINGLE_AUC and cost <= BEST_SINGLE_COST / 10,
    }

    # --- secondary: did the pair decorrelate? ---
    # Measured on the POOLED in-distribution rows: within residual_eval the
    # partner fails everything by construction, so its error vector is constant
    # and phi is 0 for every arm — a meaningless comparison.
    if base is not None:
        phi_res = res.get("pooled", {}).get("in_dist", {}).get("diversity", {}).get("mean_phi")
        phi_base = base.get("pooled", {}).get("in_dist", {}).get("diversity", {}).get("mean_phi")
        if phi_res is not None and phi_base is not None:
            out["secondary"] = {
                "phi_residual": phi_res,
                "phi_base": phi_base,
                "n_eff_residual": res["pooled"]["in_dist"]["diversity"]["n_eff"],
                "n_eff_base": base["pooled"]["in_dist"]["diversity"]["n_eff"],
                "passes": phi_res < phi_base,
            }

    # --- ood: no degradation vs the untrained base ---
    ood_sets = tuple(s for s in res["sets"] if s not in IN_DIST)
    if base is not None and ood_sets:
        rows = {}
        for s in ood_sets:
            a = res["sets"][s]["panel_auc"]["auc"]
            b = base["sets"].get(s, {}).get("panel_auc", {}).get("auc")
            rows[s] = {"residual": a, "base": b, "delta": (a - b) if b is not None else None}
        out["ood"] = {
            "per_set": rows,
            "passes": all(
                v["delta"] is None or v["delta"] > -0.02 for v in rows.values()
            ),
        }

    _print(out)
    return out


def _print(out: dict) -> None:
    print("\n=== pre-registered gates ===")
    if "primary" in out:
        p = out["primary"]
        r, u = out["beta_residual"], out["beta_uniform"]
        print(
            f"PRIMARY  beta residual {r['beta']:.4f} [{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}] "
            f"vs uniform {u['beta']:.4f} [{u['ci95'][0]:.4f},{u['ci95'][1]:.4f}] "
            f"-> {'PASS' if p['passes'] else 'FAIL'}"
        )
    if "quality" in out:
        q = out["quality"]
        print(
            f"QUALITY  panel AUC {q['panel_auc']:.4f} vs target {q['target_auc']:.3f}; "
            f"cost {q['cost_ratio_vs_best']:.3f}x best -> {'PASS' if q['passes'] else 'FAIL'}"
        )
    if "secondary" in out:
        s = out["secondary"]
        print(
            f"SECONDARY phi {s['phi_base']:+.3f} -> {s['phi_residual']:+.3f} "
            f"-> {'PASS' if s['passes'] else 'FAIL'}"
        )
    if "ood" in out:
        print(f"OOD      no-degradation -> {'PASS' if out['ood']['passes'] else 'FAIL'}")
        for name, v in out["ood"]["per_set"].items():
            d = f"{v['delta']:+.4f}" if v["delta"] is not None else "n/a"
            print(f"           {name:22s} residual {v['residual']:.4f}  delta {d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(ARTIFACTS_DIR / "boost" / "panel_report.json"))
    ap.add_argument("--trainee-cost", type=float, default=0.0)
    args = ap.parse_args()
    result = evaluate(args.report, trainee_cost=args.trainee_cost)
    out = Path(args.report).parent / "gates.json"
    out.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nwrote {out}")
