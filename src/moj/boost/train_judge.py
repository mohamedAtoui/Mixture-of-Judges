"""LoRA-SFT a small open model into a judge, from ground-truth-labelled groups.

Arms of the boosted-judges experiment (identical budget, different data):
  A `residual` — trained on the partner judge's failures (+10% replay)
  B `uniform`  — same number of examples drawn uniformly (the control that
                 separates residual-targeting from generic judge fine-tuning)
  C untrained base (no run needed)

The trainee is deliberately small (Qwen3-4B): the claim is that a cheap,
targeted complement changes the panel, not that a big model judges well.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from moj.config import ARTIFACTS_DIR


def train(
    sft_path: str | Path,
    run_name: str,
    base_model: str = "Qwen/Qwen3-4B",
    epochs: float = 2.0,
    learning_rate: float = 1e-4,
    lora_r: int = 32,
    max_seq_len: int = 4096,
    out_dir: Path | None = None,
    seed: int = 0,
) -> Path:
    import torch
    from datasets import Dataset as HFDataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    with open(sft_path) as f:
        rows = [json.loads(line) for line in f]
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    # Render chat once; train on the full rendered text (prompt tokens
    # contribute loss too, but identically across arms, so comparisons hold).
    def render(messages: list[dict]) -> str:
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        except TypeError:  # template doesn't take the flag
            return tokenizer.apply_chat_template(messages, tokenize=False)

    texts = [render(r["messages"]) for r in rows]
    dataset = HFDataset.from_dict({"text": texts})
    out_dir = out_dir or ARTIFACTS_DIR / "boost" / "judges" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    args = SFTConfig(
        output_dir=str(out_dir),
        run_name=run_name,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        max_length=max_seq_len,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        logging_steps=5,
        # Modal can preempt a container and restart the function from its input.
        # With save_strategy="no" that discarded ~1.5 GPU-hours mid-run, and the
        # arms must train for identical budgets, so shortening the retry is not
        # an option. Periodic checkpoints let a restart resume instead.
        save_strategy="steps",
        save_steps=50,
        save_total_limit=1,
        seed=seed,
        report_to=[],
    )
    trainer = SFTTrainer(
        model=base_model,
        args=args,
        train_dataset=dataset,
        peft_config=LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )
    # Resume from the newest checkpoint if a preempted run left one behind.
    resume = any(out_dir.glob("checkpoint-*"))
    if resume:
        print(f"resuming from checkpoint in {out_dir}")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(out_dir / "final"))
    print(f"saved judge adapter -> {out_dir / 'final'} ({len(rows)} examples, {epochs} epochs)")
    return out_dir / "final"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--epochs", type=float, default=2.0)
    args = ap.parse_args()
    train(args.sft, args.run_name, base_model=args.base_model, epochs=args.epochs)
