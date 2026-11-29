"""Final evaluation on the held-out test split.

Verifiable domains are scored against ground truth (no judge in the loop, so
the comparison between arms can't be gamed by the judges that trained them).
Chat is scored as a win-rate against the base model, adjudicated by the
held-out evaluator — a model deliberately kept out of the training judge pool.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

import numpy as np

from moj.config import ARTIFACTS_DIR, load_config
from moj.data.generate import load_completions
from moj.data.ground_truth import code_correct, math_correct
from moj.judges.client import JudgeClient
from moj.judges.rubrics import PAIRWISE_MAX_TOKENS, pairwise_messages, parse_pairwise


def verifiable_scores(rows: list[dict]) -> dict:
    """Exact-match on math, pass@1 on code, over rows carrying completions."""
    math_hits, code_hits = [], []
    for r in rows:
        comp = r["completions"][0]
        if r["domain"] == "math":
            math_hits.append(float(math_correct(comp, r["answer"])))
        elif r["domain"] == "code":
            code_hits.append(float(code_correct(comp, r["tests"])))
    out = {}
    if math_hits:
        out["math_exact_match"] = float(np.mean(math_hits))
        out["math_n"] = len(math_hits)
    if code_hits:
        out["code_pass@1"] = float(np.mean(code_hits))
        out["code_n"] = len(code_hits)
    return out


async def chat_win_rate(
    trained_rows: list[dict],
    base_rows: list[dict],
    evaluator: str,
    client: JudgeClient,
    seed: int = 0,
) -> dict:
    """Win-rate of the trained model over the base model on chat prompts."""
    base_by_id = {r["id"]: r for r in base_rows}
    pairs = [
        (r, base_by_id[r["id"]])
        for r in trained_rows
        if r["domain"] == "chat" and r["id"] in base_by_id
    ]
    if not pairs:
        return {}

    rng = random.Random(seed)
    # Randomize side per prompt so position bias cancels
    sides = [rng.random() < 0.5 for _ in pairs]

    async def one(pair, trained_is_a):
        trained, base = pair
        t, b = trained["completions"][0], base["completions"][0]
        a, b_side = (t, b) if trained_is_a else (b, t)
        try:
            text = await client.complete(
                evaluator, pairwise_messages(trained["prompt"], a, b_side), max_tokens=PAIRWISE_MAX_TOKENS
            )
        except Exception:
            return None
        pick = parse_pairwise(text)
        if pick is None:
            return None
        return (pick == "A") == trained_is_a

    verdicts = [v for v in await asyncio.gather(*(one(p, s) for p, s in zip(pairs, sides))) if v is not None]
    if not verdicts:
        return {}
    return {"chat_win_rate": float(np.mean(verdicts)), "chat_n": len(verdicts)}


async def evaluate_checkpoint(
    run_name: str,
    lora_path: str | None = None,
    base_completions: str | None = None,
    config_path: str | None = None,
    limit: int | None = None,
) -> dict:
    """Generate on the test split with the trained adapter, then score it."""
    from moj.data.generate import run as generate_run

    cfg = load_config(config_path)
    out_dir = ARTIFACTS_DIR / "eval" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    comp_path = generate_run(
        "test",
        cfg.train.policy_model,
        n=1,
        temperature=0.0,
        backend="vllm",
        lora_path=lora_path,
        limit=limit,
        out_path=out_dir / "completions.jsonl",
    )
    rows = load_completions(comp_path)
    metrics = verifiable_scores(rows)

    if base_completions and Path(base_completions).exists():
        client = JudgeClient()
        metrics |= await chat_win_rate(
            rows,
            load_completions(base_completions),
            cfg.judge_pool.held_out_evaluator,
            client,
            seed=cfg.data.seed,
        )
        prices = {cfg.judge_pool.held_out_evaluator: (1.25, 10.0)}
        metrics["eval_judge_spend"] = client.usage.cost(prices)

    metrics["run_name"] = run_name
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--lora-path", default=None)
    ap.add_argument("--base-completions", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    asyncio.run(
        evaluate_checkpoint(
            args.run_name,
            lora_path=args.lora_path,
            base_completions=args.base_completions,
            config_path=args.config,
            limit=args.limit,
        )
    )
