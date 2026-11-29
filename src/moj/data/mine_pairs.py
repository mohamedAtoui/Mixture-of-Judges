"""Mine *discriminative* judging problems — the fix for v1's core flaw.

v1 asked judges to score two base-policy completions per prompt and counted a
judge correct only if it matched ground truth on both. On 585 rows only 46 had
one right and one wrong completion; the rest were unanimous-easy or
unanimous-hard, where every judge scores the same and no ranking signal exists.
Judge spread on those 46 rows was 42 points versus 9 overall — the signal was
real but diluted ~13x.

v2 therefore mines groups that are discriminative *by construction*: sample n
completions per prompt, verify each against ground truth, and keep only prompts
that produced both correct and incorrect completions. Every retained group can
separate a good judge from a bad one.

Two details that matter downstream:
- Each group's completion order is shuffled with a per-prompt seed and frozen,
  so every judge scores the identical ordering (position bias becomes a constant
  across judges rather than noise between them).
- Only `router_val` and leftover `router_train` prompts are eligible. `rl_train`
  and `test` are never mined, so no judge-quality estimate, difficulty predictor
  or cascade threshold is ever fit on prompts used for RL or final evaluation.

Usage:
  python -m moj.data.mine_pairs --n 8 --limit 800
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from moj.config import ARTIFACTS_DIR, load_config
from moj.data.build_dataset import load_split
from moj.data.ground_truth import code_correct, math_correct

# A group needs at least this many correct AND incorrect completions to be kept.
# 1/1 is the true requirement: within-group AUC is defined as soon as there is
# one of each, and a 1-vs-7 split still contributes 7 ranked comparisons. A first
# pass at 2/2 discarded 106 of 240 usable groups (13% of all prompts) for no
# statistical gain — the balance of a group is recorded in `n_correct` so a
# stricter subset can still be selected downstream without re-generating.
MIN_CORRECT = 1
MIN_INCORRECT = 1

VERIFIABLE_DOMAINS = ("math", "code")


def verify(row: dict, completions: list[str]) -> list[bool]:
    """Ground-truth each completion. Only defined for verifiable domains."""
    if row["domain"] == "math":
        return [math_correct(c, row["answer"]) for c in completions]
    if row["domain"] == "code":
        return [code_correct(c, row["tests"]) for c in completions]
    raise ValueError(f"{row['domain']} has no ground truth")


def build_group(row: dict, completions: list[str], labels: list[bool]) -> dict | None:
    """Keep mixed-correctness groups only, in a frozen per-prompt shuffle."""
    if len(completions) != len(labels):
        raise ValueError(
            f"{row['id']}: {len(completions)} completions but {len(labels)} labels — "
            "a desync here would silently mislabel training data"
        )
    if sum(labels) < MIN_CORRECT or (len(labels) - sum(labels)) < MIN_INCORRECT:
        return None
    order = list(range(len(completions)))
    random.Random(f"order-{row['id']}").shuffle(order)
    return {
        "id": row["id"],
        "domain": row["domain"],
        "prompt": row["prompt"],
        "completions": [completions[i] for i in order],
        "labels": [bool(labels[i]) for i in order],
        # Balance of the group, so a stricter subset can be selected later
        # without paying to generate completions again.
        "n_correct": int(sum(labels)),
        "n_total": len(labels),
        "answer": row.get("answer"),
        "tests": row.get("tests"),
    }


def eligible_prompts(used_ids: set[str] | None = None) -> list[dict]:
    """router_val + leftover router_train, verifiable domains only.

    rl_train and test are deliberately excluded — see module docstring.
    """
    rows = load_split("router_val") + load_split("router_train")
    used_ids = used_ids or set()
    seen: set[str] = set()
    out = []
    for r in rows:
        if r["domain"] not in VERIFIABLE_DOMAINS or r["id"] in seen or r["id"] in used_ids:
            continue
        seen.add(r["id"])
        out.append(r)
    return out


def numina_prompts(n: int, seed: int = 0) -> list[dict]:
    """Fresh math prompts from NuminaMath-CoT (verifiable via \\boxed answers).

    Used for the boosted-judges experiment, which needs far more residual
    groups than our original splits can supply. Two guards:
    - keep only problems whose reference solution has an extractable final
      answer (proof-style problems can't be machine-verified);
    - drop any problem whose text appears in ANY of our four splits, so the
      leakage discipline (rl_train/test never mined) survives the new source.
    """
    import random

    from datasets import load_dataset

    from moj.data.ground_truth import extract_final_answer

    exclude = set()
    for split in ("router_train", "router_val", "rl_train", "test"):
        try:
            exclude.update(r["prompt"].strip() for r in load_split(split))
        except FileNotFoundError:
            continue

    ds = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
    rng = random.Random(seed)
    # Stream ~4x the target so filtering still leaves enough, then subsample
    pool: list[dict] = []
    for i, ex in enumerate(ds):
        if len(pool) >= n * 4 or i > n * 40:
            break
        problem = ex["problem"].strip()
        if len(problem) > 1500 or problem in exclude:
            continue
        answer = extract_final_answer(ex["solution"])
        if not answer:
            continue
        pool.append(
            {"id": f"numina-{i}", "domain": "math", "prompt": problem, "answer": ex["solution"]}
        )
    rng.shuffle(pool)
    return pool[:n]


def mine(
    n: int = 8,
    temperature: float = 1.0,
    max_tokens: int = 1536,
    limit: int | None = None,
    model: str | None = None,
    backend: str = "vllm",
    config_path: str | None = None,
    out_path: Path | None = None,
    source: str = "splits",  # splits | numina
) -> Path:
    """Generate n completions per eligible prompt and keep the mixed groups."""
    from moj.data.generate import generate_hf, generate_vllm

    cfg = load_config(config_path)
    model = model or cfg.train.policy_model
    if source == "numina":
        rows = numina_prompts(limit or 16000, seed=cfg.data.seed)
    else:
        rows = eligible_prompts()
        if limit:
            rows = rows[:limit]
    print(f"mining {len(rows)} eligible prompts | model={model} | n={n} temp={temperature}")

    gen = generate_vllm if backend == "vllm" else generate_hf
    completions = gen(rows, model, n, temperature, max_tokens)

    groups, stats = [], {"all_correct": 0, "all_wrong": 0, "kept": 0, "too_lopsided": 0}
    for row, comps in zip(rows, completions):
        labels = verify(row, comps)
        n_ok = sum(labels)
        if n_ok == len(labels):
            stats["all_correct"] += 1
        elif n_ok == 0:
            stats["all_wrong"] += 1
        group = build_group(row, comps, labels)
        if group is None:
            if 0 < n_ok < len(labels):
                stats["too_lopsided"] += 1
            continue
        stats["kept"] += 1
        groups.append(group)

    default_name = "groups.jsonl" if source == "splits" else f"groups_{source}.jsonl"
    out_path = out_path or ARTIFACTS_DIR / "mined" / default_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.writelines(json.dumps(g) + "\n" for g in groups)

    by_domain: dict[str, int] = {}
    for g in groups:
        by_domain[g["domain"]] = by_domain.get(g["domain"], 0) + 1
    print(f"\nkept {len(groups)} discriminative groups -> {out_path}")
    print(f"  by domain: {by_domain}")
    print(
        f"  discarded: {stats['all_correct']} all-correct, {stats['all_wrong']} all-wrong, "
        f"{stats['too_lopsided']} mixed but under the {MIN_CORRECT}/{MIN_INCORRECT} threshold"
    )
    if groups:
        rate = sum(sum(g["labels"]) for g in groups) / sum(len(g["labels"]) for g in groups)
        print(f"  correct-completion rate within kept groups: {rate:.2f} (0.5 is ideal)")
    return out_path


def load_groups(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    mine(
        n=args.n,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        limit=args.limit,
        model=args.model,
        backend=args.backend,
        config_path=args.config,
    )
