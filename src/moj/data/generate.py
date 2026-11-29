"""Generate completions from a policy model for a split.

Used twice: (1) to produce the base-model completions that judge calibration
scores, so judges are calibrated on the same distribution they will reward
during RL; (2) to produce eval completions from trained checkpoints.

Backends: vLLM (fast, used on Modal) or transformers (fallback, works on Mac
for tiny models). Output is one jsonl row per prompt with a list of completions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from moj.config import ARTIFACTS_DIR
from moj.data.build_dataset import load_split

SYSTEM_PROMPT = (
    "You are a helpful assistant. For math problems, reason step by step and put "
    "your final answer in \\boxed{}. For coding problems, return the solution in a "
    "```python code block."
)


def render_prompt(tokenizer, user_prompt: str, system: str = SYSTEM_PROMPT) -> str:
    """Render one chat prompt to text, with reasoning-trace mode disabled.

    Measured on Qwen3-1.7B over 24 MATH prompts at a 1024-token cap
    (`modal run modal_app.py::preflight`): leaving thinking on truncated 67% of
    completions and produced a \\boxed answer only 33% of the time (accuracy
    0.375); turning it off cut truncation to 21%, raised the boxed rate to 79%
    and accuracy to 0.625, at roughly half the tokens. Truncated answers poison
    the reward signal, so we render prompts ourselves rather than letting the
    trainer apply the template with defaults.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        # Tokenizer's template doesn't take the flag (non-Qwen models)
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def _chat_prompts(rows: list[dict], tokenizer) -> list[str]:
    return [render_prompt(tokenizer, r["prompt"]) for r in rows]


def generate_vllm(
    rows: list[dict],
    model: str,
    n: int,
    temperature: float,
    max_tokens: int,
    lora_path: str | None = None,
) -> list[list[str]]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, enable_lora=lora_path is not None, max_lora_rank=64, dtype="bfloat16")
    params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=0)
    lora_req = LoRARequest("adapter", 1, lora_path) if lora_path else None
    outputs = llm.generate(_chat_prompts(rows, tokenizer), params, lora_request=lora_req)
    return [[o.text for o in out.outputs] for out in outputs]


def generate_hf(
    rows: list[dict],
    model: str,
    n: int,
    temperature: float,
    max_tokens: int,
) -> list[list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float32)
    lm.eval()
    results = []
    for text in _chat_prompts(rows, tokenizer):
        enc = tokenizer(text, return_tensors="pt")
        out = lm.generate(
            **enc,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            max_new_tokens=max_tokens,
            num_return_sequences=n,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen = out[:, enc["input_ids"].shape[1] :]
        results.append(tokenizer.batch_decode(gen, skip_special_tokens=True))
    return results


def run(
    split: str,
    model: str,
    n: int = 2,
    temperature: float = 0.8,
    max_tokens: int = 1024,
    backend: str = "vllm",
    lora_path: str | None = None,
    limit: int | None = None,
    out_path: Path | None = None,
) -> Path:
    rows = load_split(split)
    if limit:
        rows = rows[:limit]
    if backend == "vllm":
        completions = generate_vllm(rows, model, n, temperature, max_tokens, lora_path)
    else:
        completions = generate_hf(rows, model, n, temperature, max_tokens)

    out_path = out_path or ARTIFACTS_DIR / "completions" / f"{split}__{model.replace('/', '_')}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.writelines(json.dumps({**row, "completions": comps}) + "\n" for row, comps in zip(rows, completions))
    print(f"wrote {len(rows)} rows -> {out_path}")
    return out_path


def load_completions(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--lora-path", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(
        args.split,
        args.model,
        n=args.n,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        backend=args.backend,
        lora_path=args.lora_path,
        limit=args.limit,
    )
