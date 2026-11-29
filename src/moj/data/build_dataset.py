"""Assemble the multi-domain prompt pool and experiment splits.

Domains: math (GSM8K + MATH), code (MBPP), chat (UltraFeedback binarized).
Each row: {id, domain, prompt, answer (math), tests (code), chosen/rejected (chat)}.

Splits (disjoint, stratified by domain):
- router_train: unlabeled prompts for clustering
- router_val:   prompts for judge calibration (per-sample judge quality labels)
- rl_train:     prompts for GRPO training
- test:         held-out final eval, never judged during training

Usage: python -m moj.data.build_dataset [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

from moj.config import DATA_DIR, load_config

SPLIT_NAMES = ["router_train", "router_val", "rl_train", "test"]


def _load_math(rng: random.Random) -> list[dict]:
    rows: list[dict] = []
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    for i, ex in enumerate(gsm):
        answer = ex["answer"].split("####")[-1].strip()
        rows.append(
            {"id": f"gsm8k-{i}", "domain": "math", "prompt": ex["question"], "answer": answer}
        )
    try:
        math_ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="train")
        for i, ex in enumerate(math_ds):
            rows.append(
                {
                    "id": f"math-{i}",
                    "domain": "math",
                    "prompt": ex["problem"],
                    "answer": ex["solution"],  # boxed answer extracted at grading time
                }
            )
    except Exception as e:  # MATH mirror occasionally moves; GSM8K alone still works
        print(f"WARN: could not load MATH-lighteval ({e}); continuing with GSM8K only")
    rng.shuffle(rows)
    return rows


def _load_code(rng: random.Random) -> list[dict]:
    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train+validation+test")
    rows = []
    for ex in mbpp:
        prompt = (
            f"{ex['text']}\n\nYour solution must pass these tests:\n"
            + "\n".join(ex["test_list"])
            + "\n\nWrite only the Python code, inside a ```python code block."
        )
        rows.append(
            {
                "id": f"mbpp-{ex['task_id']}",
                "domain": "code",
                "prompt": prompt,
                "tests": ex["test_list"],
            }
        )
    rng.shuffle(rows)
    return rows


def _load_chat(rng: random.Random, limit: int = 6000) -> list[dict]:
    uf = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    idx = list(range(len(uf)))
    rng.shuffle(idx)
    rows = []
    for i in idx[:limit]:
        ex = uf[i]
        rows.append(
            {
                "id": f"uf-{i}",
                "domain": "chat",
                "prompt": ex["prompt"],
                "chosen": ex["chosen"][-1]["content"],
                "rejected": ex["rejected"][-1]["content"],
            }
        )
    return rows


def build(config_path: str | None = None, out_dir: Path | None = None) -> dict[str, list[dict]]:
    cfg = load_config(config_path)
    rng = random.Random(cfg.data.seed)
    out_dir = out_dir or DATA_DIR

    pools = {"math": _load_math(rng), "code": _load_code(rng), "chat": _load_chat(rng)}
    for d, rows in pools.items():
        print(f"{d}: {len(rows)} prompts")

    sizes = {
        "router_train": cfg.data.n_router_train,
        "router_val": cfg.data.n_router_val,
        "rl_train": cfg.data.n_rl_train,
        "test": cfg.data.n_test,
    }
    total = sum(sizes.values())
    splits: dict[str, list[dict]] = {name: [] for name in SPLIT_NAMES}
    # Equal thirds per domain within each split; MBPP is small so cap at pool size
    for rows in pools.values():
        want = min(len(rows), total // 3)
        cursor = 0
        for name in SPLIT_NAMES:
            take = round(want * sizes[name] / total)
            splits[name].extend(rows[cursor : cursor + take])
            cursor += take

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        rng.shuffle(rows)
        path = out_dir / f"{name}.jsonl"
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"wrote {len(rows):5d} rows -> {path}")
    return splits


def load_split(name: str, data_dir: Path | None = None) -> list[dict]:
    path = (data_dir or DATA_DIR) / f"{name}.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    build(args.config)
