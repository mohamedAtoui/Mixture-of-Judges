"""Figures from the router report and experiment metrics.

  python -m moj.analysis.plots --report artifacts/router/router_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from moj.config import ARTIFACTS_DIR


def _short(judge: str) -> str:
    return judge.split("/")[-1][:24]


def cluster_heatmap(report: dict, out_path: Path, k: int | None = None) -> Path:
    """Judge accuracy per cluster — the figure that shows whether specialization exists."""
    k = k or report["best_k"]
    entry = report["sweep"][str(k)] if str(k) in report["sweep"] else report["sweep"][k]
    matrix = entry["clusters"]["quality_matrix"]
    judges = list(matrix)
    data = np.array([matrix[j] for j in judges])

    # Order clusters by dominant domain so the block structure is visible
    mix = entry["clusters"].get("domain_mix_per_cluster", {})
    def dominant(ci: int) -> str:
        counts = mix.get(str(ci), {})
        return max(counts, key=counts.get) if counts else "?"

    order = sorted(range(data.shape[1]), key=lambda c: (dominant(c), c))
    data = data[:, order]

    fig, ax = plt.subplots(figsize=(max(6, len(order) * 0.55), 0.5 * len(judges) + 2.2))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_yticks(range(len(judges)), [_short(j) for j in judges])
    ax.set_xticks(range(len(order)), [f"{c}\n{dominant(c)[:4]}" for c in order], fontsize=7)
    ax.set_xlabel("cluster (dominant domain)")
    ax.set_title(f"Judge accuracy per cluster (k={k})")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if data[i, j] == data[:, j].max():
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.6))
    fig.colorbar(im, ax=ax, label="accuracy")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def sweep_curve(report: dict, out_path: Path) -> Path:
    """Routed vs baselines as the number of clusters grows."""
    ks = sorted(int(k) for k in report["sweep"])
    entries = [report["sweep"][str(k)] if str(k) in report["sweep"] else report["sweep"][k] for k in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, [e["routed_accuracy"] for e in entries], "o-", label="routed (ours)")
    ax.axhline(entries[0]["best_single_accuracy"], ls="--", c="gray", label="best single judge")
    ax.axhline(entries[0]["mean_judge_accuracy"], ls=":", c="gray", label="mean judge")
    ax.axhline(entries[0]["oracle_accuracy"], ls="-.", c="k", label="oracle (ceiling)")
    ax.set_xlabel("number of clusters (k)")
    ax.set_ylabel("judge accuracy on held-out prompts")
    ax.set_title("Routing gain vs cluster count")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def cost_quality(metrics: list[dict], out_path: Path) -> Path:
    """Headline figure: each arm's eval quality against what its judging cost."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in metrics:
        quality = np.mean(
            [v for key, v in m.items() if key in {"math_exact_match", "code_pass@1", "chat_win_rate"}]
        )
        ax.scatter(m.get("judge_spend", 0.0), quality, s=90)
        ax.annotate(m["run_name"], (m.get("judge_spend", 0.0), quality), fontsize=8,
                    xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel("judge API spend during training ($)")
    ax.set_ylabel("mean eval quality")
    ax.set_title("Quality vs judging cost")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(ARTIFACTS_DIR / "router" / "router_report.json"))
    ap.add_argument("--out-dir", default=str(ARTIFACTS_DIR / "figures"))
    args = ap.parse_args()

    report = json.loads(Path(args.report).read_text())
    out = Path(args.out_dir)
    print("wrote", cluster_heatmap(report, out / "cluster_judge_heatmap.png"))
    print("wrote", sweep_curve(report, out / "cluster_sweep.png"))
