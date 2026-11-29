"""Paper figures from the v2 calibration file.

  python -m moj.analysis.figures --calibration artifacts/calibration_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moj.analysis.diagnostics import errors_from_rows, load_v2, phi
from moj.config import ARTIFACTS_DIR
from moj.judges.metrics import aggregate

# Measured $/call: probed output tokens x list price (see docs/results.md)
COST_PER_CALL = {
    "qwen/qwen3-235b-a22b-2507": 0.00011,
    "qwen/qwen3-235b-a22b-2507#strict": 0.00011,
    "qwen/qwen3-coder": 0.00078,
    "openai/gpt-oss-120b": 0.00023,
    "google/gemma-3-27b-it": 0.00031,
    "deepseek/deepseek-v4-flash": 0.00031,
    "qwen/qwen3.6-35b-a3b": 0.00394,
}


def short(j: str) -> str:
    return j.split("/")[-1].replace("-instruct", "").replace("-a22b-2507", "")


def cost_quality(path: str | Path, out: Path) -> Path:
    """The headline: judge quality against judge cost, log-x."""
    with open(path) as f:
        raw = [json.loads(line) for line in f]
    lw = [r for r in raw if r["kind"] == "listwise"]
    judges = sorted({j for r in lw for j in r["scores"]})

    xs, ys, names = [], [], []
    for j in judges:
        pairs = [(r["scores"][j], r["labels"]) for r in lw if j in r["scores"]]
        agg = aggregate(pairs)
        if "auc" not in agg:
            continue
        xs.append(COST_PER_CALL.get(j, float("nan")) * 1000)
        ys.append(agg["auc"])
        names.append(short(j))

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.scatter(xs, ys, s=90, zorder=3, color="#2b6cb0")
    for x, y, n in zip(xs, ys, names):
        ax.annotate(n, (x, y), fontsize=8, xytext=(6, -3), textcoords="offset points")

    best_i = int(np.argmax(ys))
    # Pareto frontier: nothing cheaper is also better
    order = np.argsort(xs)
    front_x, front_y, best = [], [], -1.0
    for i in order:
        if ys[i] > best:
            best = ys[i]
            front_x.append(xs[i])
            front_y.append(ys[i])
    ax.plot(front_x, front_y, "--", color="#a0aec0", zorder=2, label="Pareto frontier")
    ax.axhline(ys[best_i], color="#e53e3e", lw=0.8, ls=":", label="best judge")
    ax.set_xscale("log")
    ax.set_xlabel("judging cost ($ per 1k groups, measured)")
    ax.set_ylabel("within-group AUC vs ground truth")
    ax.set_title("Judge selection dominates judge routing")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25, zorder=0)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def correlation_heatmap(path: str | Path, out: Path) -> Path:
    """Why routing fails: judges make the same mistakes."""
    rows, judges = load_v2(path)
    errs = errors_from_rows(rows, judges)
    n = len(judges)
    m = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = phi(errs[judges[i]], errs[judges[j]])

    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(m, cmap="RdYlGn_r", vmin=0, vmax=1)
    labels = [short(j) for j in judges]
    ax.set_xticks(range(n), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7)
    off = m[~np.eye(n, dtype=bool)]
    ax.set_title(f"Judge error correlation (mean off-diagonal φ = {off.mean():.2f})")
    fig.colorbar(im, ax=ax, label="φ")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", default=str(ARTIFACTS_DIR / "calibration_v2.jsonl"))
    ap.add_argument("--out-dir", default=str(ARTIFACTS_DIR / "figures"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    print("wrote", cost_quality(args.calibration, out / "cost_quality.png"))
    print("wrote", correlation_heatmap(args.calibration, out / "judge_correlation.png"))
