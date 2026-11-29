"""Split mined groups into the partner's residual (its failures) and its passes.

The residual is the entire point of the boosted-judges experiment: groups the
partner judge ranks at or below chance are the only places a second judge can
add information. We split them prompt-disjointly into train and eval so the
trainee is never scored on an item it saw, and we keep a matched-size uniform
sample as the control arm's training set (same LoRA budget, untargeted data —
the comparison that isolates *residual-targeting* from generic fine-tuning).

Usage:
  python -m moj.boost.residual --scores artifacts/partner_scores.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from moj.config import ARTIFACTS_DIR
from moj.judges.metrics import within_group_auc

RESIDUAL_AUC = 0.5  # at-or-below chance = the partner failed this group


def split(
    scores_path: str | Path,
    groups_path: str | Path | None = None,
    partner: str = "openai/gpt-oss-120b",
    eval_frac: float = 0.3,
    seed: int = 0,
    out_dir: Path | None = None,
) -> dict:
    """Read partner-scored groups, emit residual/uniform train sets + eval holdouts.

    `scores_path` rows carry the partner's verdict but only the 4-completion
    subsample it saw. `groups_path` (the mined file) carries all 8 completions,
    which SFT augmentation and the panel evaluator both need — so when it is
    given we merge the full group in, keyed by prompt id.
    """
    with open(scores_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if r.get("kind") == "listwise" and partner in r.get("scores", {})]

    if groups_path:
        with open(groups_path) as f:
            full = {g["id"]: g for g in (json.loads(line) for line in f)}
        merged = []
        for r in rows:
            g = full.get(r["id"])
            if g is None:
                continue
            # Keep the partner's scores and the labels of the subsample it saw,
            # alongside the complete group for downstream re-subsampling.
            merged.append({**g, "scores": r["scores"], "subsample_labels": r["labels"]})
        rows = merged

    residual, passed = [], []
    for r in rows:
        # The partner's AUC must be computed on the labels of the subsample it
        # actually scored, not the full group's labels.
        judged_labels = r.get("subsample_labels", r["labels"])
        auc = within_group_auc(r["scores"][partner], judged_labels)
        if auc is None:
            continue
        r["partner_auc"] = auc
        (residual if auc <= RESIDUAL_AUC else passed).append(r)

    rng = random.Random(seed)
    rng.shuffle(residual)
    rng.shuffle(passed)

    n_eval = max(1, int(len(residual) * eval_frac))
    res_eval, res_train = residual[:n_eval], residual[n_eval:]
    # Pass-side eval mirrors the residual eval so panel metrics (beta, AUC) are
    # measured on the full distribution, not just the hard slice.
    pass_eval, pass_rest = passed[: n_eval * 3], passed[n_eval * 3 :]
    # Uniform control: same size as residual train, drawn from the full mix
    uniform_pool = pass_rest + res_train
    rng.shuffle(uniform_pool)
    uniform_train = uniform_pool[: len(res_train)]

    out_dir = out_dir or ARTIFACTS_DIR / "boost"
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = {
        "residual_train": res_train,
        "residual_eval": res_eval,
        "pass_eval": pass_eval,
        "uniform_train": uniform_train,
        # Replay pool for the residual arm: groups the partner handled fine, so
        # the trainee doesn't collapse into "score everything low". Disjoint from
        # pass_eval by construction, which is what keeps replay leakage-free.
        "pass_train": pass_rest,
    }
    for name, subset in sets.items():
        with open(out_dir / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in subset)

    # Leakage guard: no prompt id may appear in both a train set and an eval set
    train_ids = (
        {r["id"] for r in res_train}
        | {r["id"] for r in uniform_train}
        | {r["id"] for r in pass_rest}
    )
    eval_ids = {r["id"] for r in res_eval} | {r["id"] for r in pass_eval}
    overlap = train_ids & eval_ids
    if overlap:
        raise RuntimeError(f"train/eval overlap on {len(overlap)} prompt ids — refusing to write")

    stats = {
        "n_groups": len(rows),
        "partner_fail_rate": len(residual) / max(1, len(residual) + len(passed)),
        **{k: len(v) for k, v in sets.items()},
    }
    print(json.dumps(stats, indent=2))
    (out_dir / "split_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(ARTIFACTS_DIR / "partner_scores.jsonl"))
    ap.add_argument("--groups", default=None, help="mined groups file, to merge completions back in")
    ap.add_argument("--partner", default="openai/gpt-oss-120b")
    ap.add_argument("--eval-frac", type=float, default=0.3)
    args = ap.parse_args()
    split(args.scores, groups_path=args.groups, partner=args.partner, eval_frac=args.eval_frac)
