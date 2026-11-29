"""End-to-end dry run with synthetic judges — no API keys, no GPU, no spend.

Fabricates a calibration file where judges genuinely specialize by domain, then
runs the real fit_router pipeline and plotting over it. Use this to check the
plumbing (and to see what the output looks like) before paying for real judges.

  uv run python scripts/offline_demo.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from moj.analysis.plots import cluster_heatmap, sweep_curve
from moj.config import ExperimentConfig, JudgePoolConfig, JudgeSpec, RouterConfig
from moj.routing import fit_router

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "demo"

# Each judge is strong in one domain and mediocre elsewhere — the structure the
# router is supposed to discover.
PROFILES = {
    "demo/math-specialist": {"math": 0.92, "code": 0.45, "chat": 0.55},
    "demo/code-specialist": {"math": 0.48, "code": 0.90, "chat": 0.52},
    "demo/chat-specialist": {"math": 0.50, "code": 0.47, "chat": 0.88},
    "demo/generalist": {"math": 0.70, "code": 0.68, "chat": 0.69},
}

STEMS = {
    "math": ["compute the derivative of", "solve the equation", "evaluate the integral of",
             "find the probability that", "simplify the expression"],
    "code": ["write a python function to", "fix the failing test in", "refactor this class so",
             "implement a generator that", "debug this stack trace from"],
    "chat": ["explain in simple terms why", "write a friendly email about", "summarize the debate over",
             "give advice to someone who", "describe the history of"],
}


def make_calibration(n: int = 900, seed: int = 0) -> tuple[Path, Path]:
    rng = random.Random(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    calib, structure = [], []
    for i in range(n):
        domain = ["math", "code", "chat"][i % 3]
        prompt = f"{rng.choice(STEMS[domain])} case {i} variant {rng.randint(0, 9999)}"
        targets = {j: int(rng.random() < p[domain]) for j, p in PROFILES.items()}
        calib.append({"id": f"d{i}", "input": prompt, "domain": domain, "targets": targets})
        structure.append({"id": f"s{i}", "prompt": prompt, "domain": domain})

    calib_path, struct_path = OUT / "calibration.jsonl", OUT / "structure.jsonl"
    for path, rows in [(calib_path, calib), (struct_path, structure)]:
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    return calib_path, struct_path


def main() -> None:
    calib_path, struct_path = make_calibration()
    config_path = OUT / "demo_config.yaml"
    cfg = ExperimentConfig(
        judge_pool=JudgePoolConfig(
            judges=[JudgeSpec(id=j, cost_input=1.0, cost_output=1.0) for j in PROFILES],
            held_out_evaluator="demo/held-out",
        ),
        router=RouterConfig(n_clusters_sweep=[3, 6, 12, 24]),
    )
    config_path.write_text(json.dumps(cfg.model_dump()))

    print("=== fitting router on synthetic judges ===")
    summary = fit_router.fit(
        calib_path,
        struct_path,
        str(config_path),
        embed_backend="hashing",  # keeps the demo torch-free
        out_dir=OUT / "router",
    )

    figs = OUT / "figures"
    print("\nwrote", cluster_heatmap(summary, figs / "cluster_judge_heatmap.png"))
    print("wrote", sweep_curve(summary, figs / "cluster_sweep.png"))

    best = summary["sweep"][summary["best_k"]]
    print("\nbest judge per cluster:")
    for ci, judge in enumerate(best["clusters"]["best_judge_per_cluster"]):
        mix = best["clusters"]["domain_mix_per_cluster"].get(str(ci), {})
        top = max(mix, key=mix.get) if mix else "?"
        print(f"  cluster {ci:2d} (mostly {top:5s}) -> {judge}")


if __name__ == "__main__":
    main()
