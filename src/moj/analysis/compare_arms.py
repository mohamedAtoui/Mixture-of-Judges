"""Compare RL arms on ground truth, with paired tests and honest power reporting.

The arms differ only in where their reward came from, and every arm is scored on
the same test prompts, so comparisons are *paired*: McNemar's test on the
per-prompt correct/incorrect disagreements is the right instrument, not two
independent proportion tests.

This also reports the minimum detectable effect for the sample actually used.
At a few hundred test prompts a 1-2 point difference is inside the noise floor,
and saying so is more useful than reporting a p-value and implying otherwise.

  python -m moj.analysis.compare_arms --arms v2-cheap-gptoss v2-best-qwen36 v2-verifiable
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from moj.config import ARTIFACTS_DIR
from moj.data.ground_truth import code_correct, math_correct


def per_prompt_correct(completions_path: str | Path) -> dict[str, bool]:
    """{prompt_id: was the greedy completion correct} for verifiable domains."""
    out: dict[str, bool] = {}
    with open(completions_path) as f:
        for line in f:
            r = json.loads(line)
            comp = (r.get("completions") or [""])[0]
            if r["domain"] == "math" and r.get("answer"):
                out[r["id"]] = math_correct(comp, r["answer"])
            elif r["domain"] == "code" and r.get("tests"):
                out[r["id"]] = code_correct(comp, r["tests"])
    return out


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """Exact-ish McNemar on the prompts both arms answered.

    Only the disagreements carry information: b01 = a wrong & b right,
    b10 = a right & b wrong.
    """
    shared = sorted(set(a) & set(b))
    b01 = sum(1 for k in shared if not a[k] and b[k])
    b10 = sum(1 for k in shared if a[k] and not b[k])
    n_disagree = b01 + b10
    if n_disagree == 0:
        return {"n": len(shared), "b01": 0, "b10": 0, "p_value": 1.0, "note": "no disagreements"}
    # Normal approximation with continuity correction (fine once n_disagree >= 10)
    chi2 = (abs(b01 - b10) - 1) ** 2 / n_disagree
    p = math.erfc(math.sqrt(chi2 / 2))
    return {
        "n": len(shared),
        "b01": b01,
        "b10": b10,
        "chi2": chi2,
        "p_value": p,
        "approximate": n_disagree < 10,
    }


def min_detectable_effect(n: int, base_rate: float = 0.5) -> float:
    """Unpaired MDE at 80% power, alpha=0.05 — the pessimistic bound.

    Reported only for context. Our arms are paired and highly correlated (they
    are the same base model trained on the same prompts), so `paired_mde` below
    is the number that actually describes this design.
    """
    if n <= 0:
        return float("nan")
    return 2.8 * math.sqrt(2 * base_rate * (1 - base_rate) / n)


def paired_mde(n: int, n_discordant: int) -> float:
    """Smallest accuracy gap McNemar could call significant, given observed discordance.

    Only prompts the two arms disagree on carry information. Significance needs
    roughly |b01 - b10| >= 1.96 * sqrt(n_disc), and that difference divided by n
    is the accuracy gap. Two arms that agree almost everywhere can therefore
    resolve a much smaller gap than an unpaired test on the same n.
    """
    if n <= 0 or n_discordant <= 0:
        return float("nan")
    return 1.96 * math.sqrt(n_discordant) / n


def compare(arm_dirs: dict[str, Path]) -> dict:
    scores = {}
    for name, d in arm_dirs.items():
        path = d / "completions.jsonl"
        if not path.exists():
            print(f"  (skipping {name}: no completions at {path})")
            continue
        scores[name] = per_prompt_correct(path)

    if not scores:
        raise SystemExit("no arm completions found — run the eval step first")

    print(f"\n{'arm':28s} {'n':>5s} {'accuracy':>9s}")
    for name, s in scores.items():
        acc = sum(s.values()) / len(s) if s else float("nan")
        print(f"  {name:26s} {len(s):5d} {acc:9.3f}")

    names = list(scores)
    n_shared = len(set.intersection(*(set(s) for s in scores.values()))) if names else 0
    print(f"\nshared prompts: {n_shared}")
    print(f"unpaired MDE (pessimistic reference): {min_detectable_effect(n_shared):.3f}\n")

    out = {"accuracy": {k: sum(v.values()) / len(v) for k, v in scores.items() if v}}
    out["n_shared"] = n_shared
    out["pairwise"] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            res = mcnemar(scores[a], scores[b])
            delta = out["accuracy"][b] - out["accuracy"][a]
            mde = paired_mde(res["n"], res["b01"] + res["b10"])
            if res["p_value"] < 0.05:
                verdict = "significant"
            elif abs(delta) < mde:
                verdict = f"indistinguishable (gap < paired MDE {mde:.3f})"
            else:
                verdict = f"underpowered (paired MDE {mde:.3f})"
            print(
                f"  {a} vs {b}: delta={delta:+.3f} "
                f"(disagree {res['b01']}/{res['b10']}) p={res['p_value']:.3f} -> {verdict}"
            )
            out["pairwise"][f"{a}|{b}"] = {
                **res,
                "delta": delta,
                "paired_mde": mde,
                "verdict": verdict,
            }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--eval-dir", default=str(ARTIFACTS_DIR / "eval"))
    args = ap.parse_args()
    base = Path(args.eval_dir)
    result = compare({a: base / a for a in args.arms})
    (base / "arm_comparison.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"\nwrote {base / 'arm_comparison.json'}")
