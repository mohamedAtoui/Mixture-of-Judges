"""Human-labelled chat preference pairs for judge calibration.

v1 measured chat judge quality against UltraFeedback, whose preference labels
are themselves GPT-4-derived. "Judge accuracy" there really meant "agreement
with an LLM annotator" — circular, and a noisy ceiling that compresses the
differences between judges we are trying to measure.

v2 uses HelpSteer2, where helpfulness is rated 0-4 by human annotators. We build
pairs from responses to the same prompt and keep only those with a clear
helpfulness margin, so the label reflects a human judgement that judges can be
scored against without circularity.

Usage: python -m moj.data.chat_pairs --margin 2 --limit 300
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from moj.config import ARTIFACTS_DIR

DATASET = "nvidia/HelpSteer2"


def build_chat_pairs(
    margin: int = 2,
    limit: int = 300,
    seed: int = 0,
    out_path: Path | None = None,
) -> Path:
    """Pair same-prompt responses whose human helpfulness scores differ by >= margin."""
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train")

    # HelpSteer2 stores one row per (prompt, response) with integer attributes;
    # consecutive rows share a prompt, so group by prompt text.
    by_prompt: dict[str, list[dict]] = {}
    for ex in ds:
        by_prompt.setdefault(ex["prompt"], []).append(
            {"response": ex["response"], "helpfulness": ex["helpfulness"]}
        )

    rng = random.Random(seed)
    pairs = []
    for prompt, responses in by_prompt.items():
        if len(responses) < 2:
            continue
        best = max(responses, key=lambda r: r["helpfulness"])
        worst = min(responses, key=lambda r: r["helpfulness"])
        if best["helpfulness"] - worst["helpfulness"] < margin:
            continue
        pairs.append(
            {
                "id": f"hs2-{len(pairs)}",
                "domain": "chat",
                "prompt": prompt,
                "chosen": best["response"],
                "rejected": worst["response"],
                "margin": best["helpfulness"] - worst["helpfulness"],
            }
        )

    rng.shuffle(pairs)
    pairs = pairs[:limit]

    out_path = out_path or ARTIFACTS_DIR / "mined" / "chat_pairs.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in pairs)

    margins: dict[int, int] = {}
    for p in pairs:
        margins[p["margin"]] = margins.get(p["margin"], 0) + 1
    print(f"wrote {len(pairs)} human-labelled chat pairs -> {out_path}")
    print(f"  helpfulness margin distribution: {dict(sorted(margins.items()))}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    build_chat_pairs(margin=args.margin, limit=args.limit, seed=args.seed)
