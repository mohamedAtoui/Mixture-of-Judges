"""Fit the judge router and decide whether routing is worth the RL spend.

The calibration set is split in half: one half builds the per-cluster judge
error vectors, the other half scores the router honestly. We sweep n_clusters
and keep the best by held-out routed accuracy.

Headline number — the go/no-go gate — is `headroom`: routed accuracy minus the
best single judge's accuracy on the held-out half. If routing buys less than ~2
points, judges aren't specializing by cluster and the RL experiments have
nothing to show.

Usage:
  python -m moj.routing.fit_router --calibration artifacts/calibration.jsonl \
      --structure data/router_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from moj.config import ARTIFACTS_DIR, load_config
from moj.routing.embed import Embedder
from moj.routing.router import JudgeRouter

ROUTER_DIR = ARTIFACTS_DIR / "router"


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def evaluate_router(router: JudgeRouter, rows: list[dict], judges: list[str]) -> dict:
    """Score the router against every baseline on held-out labeled rows."""
    results = router.route_batch([r["input"] for r in rows])
    picked = [res.judge_id for res in results]
    routed = float(np.mean([r["targets"].get(p, 0) for r, p in zip(rows, picked)]))

    per_judge = {j: float(np.mean([r["targets"][j] for r in rows])) for j in judges}
    best_single = max(per_judge, key=per_judge.get)
    # Ceiling: a perfect per-prompt judge picker
    oracle = float(np.mean([max(r["targets"].values()) for r in rows]))
    # Majority-vote ensemble of all judges — the "use everything" baseline
    ens = float(
        np.mean([np.mean([r["targets"][j] for j in judges]) >= 0.5 for r in rows])
    )
    return {
        "routed_accuracy": routed,
        "best_single_judge": best_single,
        "best_single_accuracy": per_judge[best_single],
        "mean_judge_accuracy": float(np.mean(list(per_judge.values()))),
        "ensemble_majority_accuracy": ens,
        "oracle_accuracy": oracle,
        "headroom": routed - per_judge[best_single],
        "oracle_headroom": oracle - per_judge[best_single],
        "per_judge_accuracy": per_judge,
        "judge_usage": {j: picked.count(j) / len(picked) for j in sorted(set(picked))},
    }


def fit(
    calibration_path: str | Path,
    structure_path: str | Path | None = None,
    config_path: str | None = None,
    embed_backend: str = "sentence-transformers",
    out_dir: Path | None = None,
) -> dict:
    cfg = load_config(config_path)
    judges = [j.id for j in cfg.judge_pool.judges]
    out_dir = out_dir or ROUTER_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(calibration_path)
    rng = random.Random(cfg.data.seed)
    rng.shuffle(rows)
    half = len(rows) // 2
    calib_rows, eval_rows = rows[:half], rows[half:]
    print(f"calibration rows: {len(calib_rows)}, held-out eval rows: {len(eval_rows)}")

    if structure_path:
        structure_prompts = [r["prompt"] for r in load_jsonl(structure_path)]
    else:
        structure_prompts = [r["input"] for r in calib_rows]

    embedder = Embedder(cfg.router.embedding_model, backend=embed_backend)
    calib_prompts = [r["input"] for r in calib_rows]
    calib_labels = [r["targets"] for r in calib_rows]

    sweep, best_k, best_router = {}, None, None
    for k in cfg.router.n_clusters_sweep:
        if k > len(structure_prompts) or k > len(calib_rows):
            print(f"k={k:3d}: skipped (not enough prompts)")
            continue
        router = JudgeRouter(judges, n_clusters=k, embedder=embedder, seed=cfg.data.seed)
        router.fit(structure_prompts, calib_prompts, calib_labels)
        metrics = evaluate_router(router, eval_rows, judges)

        # Domain mix per cluster makes the heatmap interpretable
        assign = router.assign(calib_prompts)
        domains: dict[str, dict[str, int]] = {}
        for lab, r in zip(assign, calib_rows):
            bucket = domains.setdefault(str(int(lab)), {})
            bucket[r["domain"]] = bucket.get(r["domain"], 0) + 1

        sweep[k] = {
            **metrics,
            "clusters": {
                "quality_matrix": router.quality_matrix(),
                "best_judge_per_cluster": router.best_judge_per_cluster(),
                "calibration_counts": router.counts_.sum(axis=0).tolist(),
                "domain_mix_per_cluster": domains,
            },
        }
        print(
            f"k={k:3d}: routed={metrics['routed_accuracy']:.3f} "
            f"best_single={metrics['best_single_accuracy']:.3f} "
            f"({metrics['best_single_judge']}) "
            f"ensemble={metrics['ensemble_majority_accuracy']:.3f} "
            f"oracle={metrics['oracle_accuracy']:.3f} "
            f"headroom={metrics['headroom']:+.3f}"
        )
        if best_k is None or metrics["routed_accuracy"] > sweep[best_k]["routed_accuracy"]:
            best_k, best_router = k, router

    if best_router is None:
        raise SystemExit("No valid router fitted — check calibration data size.")

    best_router.save(out_dir / "checkpoint")
    summary = {"best_k": best_k, "sweep": sweep}
    (out_dir / "router_report.json").write_text(json.dumps(summary, indent=2))

    head = sweep[best_k]["headroom"]
    print(f"\nbest k={best_k} -> saved to {out_dir / 'checkpoint'}")
    print(f"headroom over best single judge: {head:+.3f}")
    print(f"oracle headroom (ceiling):       {sweep[best_k]['oracle_headroom']:+.3f}")
    if head < 0.02:
        print(
            "\nGO/NO-GO: headroom < 2 points — judges are not specializing across clusters.\n"
            "Revisit the judge pool or domain mix before spending on RL runs."
        )
    else:
        print("\nGO/NO-GO: routing shows real specialization. Proceed to RL experiments.")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", default=str(ARTIFACTS_DIR / "calibration.jsonl"))
    ap.add_argument("--structure", default=None, help="jsonl of unlabeled prompts for clustering")
    ap.add_argument("--config", default=None)
    ap.add_argument(
        "--embed-backend",
        default="sentence-transformers",
        choices=["sentence-transformers", "hashing"],
    )
    args = ap.parse_args()
    fit(args.calibration, args.structure, args.config, embed_backend=args.embed_backend)
