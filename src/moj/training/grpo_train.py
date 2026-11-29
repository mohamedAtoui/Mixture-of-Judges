"""GRPO training of the small policy against a judge-derived reward.

Every experiment arm runs this exact script with a different --reward-mode, so
prompts, hyperparameters and seed are identical and the only thing that varies
is where the reward comes from.

Usage (on Modal, or any CUDA box):
  python -m moj.training.grpo_train --reward-mode routed --run-name exp1-routed
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from moj.config import ARTIFACTS_DIR, load_config
from moj.data.build_dataset import load_split
from moj.data.generate import render_prompt
from moj.training.reward import build_reward

ROUTER_CKPT = ARTIFACTS_DIR / "router" / "checkpoint"


def build_dataset(split: str, limit: int | None, domains: list[str] | None, model: str):
    """Pre-render prompts to text so we control the chat template.

    TRL applies the template itself for conversational datasets and gives no way
    to pass `enable_thinking=False`, which the preflight showed is worth ~25
    points of accuracy and half the tokens (see `render_prompt`). Handing it
    plain strings keeps that control. `raw_prompt` is carried through so the
    judge sees the question, not the template scaffolding.
    """
    from datasets import Dataset as HFDataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    rows = load_split(split)
    if domains:
        rows = [r for r in rows if r["domain"] in domains]
    if limit:
        rows = rows[:limit]
    return HFDataset.from_list(
        [
            {
                "prompt": render_prompt(tokenizer, r["prompt"]),
                "raw_prompt": r["prompt"],
                "domain": r["domain"],
                "answer": r.get("answer") or "",
                "tests": r.get("tests") or [],
            }
            for r in rows
        ]
    )


def train(
    reward_mode: str,
    run_name: str,
    config_path: str | None = None,
    output_dir: Path | None = None,
    router_path: Path | None = None,
    limit: int | None = None,
    domains: list[str] | None = None,
    smoke: bool = False,
) -> Path:
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    cfg = load_config(config_path)
    tc = cfg.train
    model = "Qwen/Qwen3-0.6B" if smoke else tc.policy_model
    if smoke:
        limit = limit or 50

    output_dir = output_dir or ARTIFACTS_DIR / "runs" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset("rl_train", limit, domains, model)
    print(f"training on {len(dataset)} prompts | model={model} | reward={reward_mode}")

    reward_fn = build_reward(
        reward_mode,
        cfg,
        router_path or ROUTER_CKPT,
        log_path=output_dir / "judgments.jsonl",
    )

    args = GRPOConfig(
        output_dir=str(output_dir),
        run_name=run_name,
        learning_rate=tc.learning_rate,
        num_generations=4 if smoke else tc.num_generations,
        per_device_train_batch_size=4 if smoke else tc.per_device_batch,
        gradient_accumulation_steps=1 if smoke else tc.grad_accum,
        num_train_epochs=1.0 if smoke else tc.epochs,
        max_prompt_length=tc.max_prompt_len,
        max_completion_length=256 if smoke else tc.max_completion_len,
        max_steps=5 if smoke else -1,
        bf16=True,
        logging_steps=1,
        save_strategy="epoch",
        seed=tc.seed,
        report_to=["wandb"] if (not smoke and os.environ.get("WANDB_API_KEY")) else [],
        # Keep every arm's sampling identical
        temperature=0.9,
    )

    trainer = GRPOTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        reward_funcs=[reward_fn],
        peft_config=LoraConfig(
            r=tc.lora_r,
            lora_alpha=tc.lora_alpha,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )
    trainer.train()
    trainer.save_model(str(output_dir / "final"))

    if hasattr(reward_fn, "spend"):
        print(f"judge API spend: ${reward_fn.spend():.2f} over {reward_fn.n_calls} calls")
    print(f"saved adapter -> {output_dir / 'final'}")
    return output_dir / "final"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward-mode", required=True, help="routed|ensemble|single:<id>|random|verifiable")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--router-path", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    train(
        args.reward_mode,
        args.run_name,
        config_path=args.config,
        router_path=Path(args.router_path) if args.router_path else None,
        limit=args.limit,
        domains=args.domains,
        smoke=args.smoke,
    )
