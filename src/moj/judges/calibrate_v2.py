"""v2 calibration: score mined discriminative groups with every judge.

Differences from v1 (`calibrate.py`), each fixing a measured problem:

- Input is mined *mixed-correctness* groups, so every row can separate a good
  judge from a bad one. v1's rows were 92% unanimous, which is why 7 judges
  looked 9 points apart instead of 42.
- Judges are scored by within-group AUC and best-of-8 accuracy rather than an
  all-or-nothing binary at a 0-10 threshold. GRPO only consumes within-group
  ranking, so this measures the judge the way it will actually be used, and
  stops penalising judges that rank correctly on an unusual scale.
- A judge is a (model, rubric) pair, so the same weights can appear twice with
  different instructions (hypothesis H-B), and a judge may be served from our
  own Modal vLLM endpoint via `base_url`.
- Raw per-completion scores are persisted, not just a verdict. Everything
  downstream — AUC, BoN, the cascade's margin trigger, cost accounting — is
  recomputed from this one file without re-billing a single call.

Usage:
  python -m moj.judges.calibrate_v2 --groups artifacts/mined/groups.jsonl \
      --chat-pairs artifacts/mined/chat_pairs.jsonl --config configs/v2.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from moj.config import ARTIFACTS_DIR, JudgeSpec, load_config
from moj.judges.client import JudgeClient
from moj.judges.metrics import aggregate
from moj.judges.rubrics import (
    LISTWISE_MAX_TOKENS,
    PAIRWISE_MAX_TOKENS,
    listwise_messages,
    pairwise_messages,
    parse_listwise,
    parse_pairwise,
)

FAILURES: Counter = Counter()

# Completions shown to judges per group. Mined groups hold 8, but judging all of
# them is dominated by reasoning-model output cost: measured, a reasoning judge
# spends ~14k output tokens on an 8-completion group versus ~6-7.6k on 4, and
# input roughly halves too. A balanced 4 still yields 4 ranked correct/incorrect
# comparisons per group, and 644 groups x 4 is far more signal than v1's 46 rows.
# Keep this equal to TrainConfig.num_generations so calibration stays
# deployment-matched to the GRPO group size.
JUDGE_K = 4


def subsample_group(group: dict, k: int = JUDGE_K) -> tuple[list[str], list[bool]]:
    """Take a balanced k-subset (half correct, half incorrect) deterministically.

    Seeded by prompt id so every judge — and every re-run — sees exactly the same
    completions in the same order.
    """
    comps, labels = group["completions"], group["labels"]
    idx_ok = [i for i, ok in enumerate(labels) if ok]
    idx_bad = [i for i, ok in enumerate(labels) if not ok]
    rng = random.Random(f"sub-{group['id']}")
    rng.shuffle(idx_ok)
    rng.shuffle(idx_bad)
    want = max(1, k // 2)
    take_ok = idx_ok[: min(want, len(idx_ok))]
    take_bad = idx_bad[: min(k - len(take_ok), len(idx_bad))]
    # If one side is short, backfill from the other so k is respected
    if len(take_ok) + len(take_bad) < k:
        take_ok += idx_ok[len(take_ok) : len(take_ok) + k - len(take_ok) - len(take_bad)]
    chosen = sorted(take_ok + take_bad)
    rng.shuffle(chosen)
    return [comps[i] for i in chosen], [labels[i] for i in chosen]


async def score_group(
    client: JudgeClient, judge: JudgeSpec, group: dict, comps: list[str]
) -> list[float] | None:
    """One listwise call: the judge scores the group's sampled completions."""
    try:
        text = await client.complete(
            judge.id,
            listwise_messages(group["prompt"], comps, rubric=judge.rubric),
            max_tokens=LISTWISE_MAX_TOKENS,
            base_url=judge.base_url,
        )
    except Exception as e:
        FAILURES[(judge.key, type(e).__name__)] += 1
        return None
    scores = parse_listwise(text, len(comps))
    if scores is None:
        FAILURES[(judge.key, "unparseable")] += 1
    return scores


async def judge_chat_pair(
    client: JudgeClient, judge: JudgeSpec, pair: dict, chosen_is_a: bool
) -> bool | None:
    """Pairwise preference against a human label; A/B order fixed by caller."""
    a, b = (
        (pair["chosen"], pair["rejected"]) if chosen_is_a else (pair["rejected"], pair["chosen"])
    )
    try:
        text = await client.complete(
            judge.id,
            pairwise_messages(pair["prompt"], a, b),
            max_tokens=PAIRWISE_MAX_TOKENS,
            base_url=judge.base_url,
        )
    except Exception as e:
        FAILURES[(judge.key, type(e).__name__)] += 1
        return None
    pick = parse_pairwise(text)
    if pick is None:
        FAILURES[(judge.key, "unparseable")] += 1
        return None
    return (pick == "A") == chosen_is_a


async def _run_group(client, judges, group, sem, judge_k: int = JUDGE_K) -> dict:
    comps, labels = subsample_group(group, judge_k)
    async with sem:
        results = await asyncio.gather(
            *(score_group(client, j, group, comps) for j in judges)
        )
    return {
        "id": group["id"],
        "domain": group["domain"],
        "kind": "listwise",
        "prompt": group["prompt"],
        # The labels of the completions actually shown, in the shown order
        "labels": labels,
        "scores": {j.key: s for j, s in zip(judges, results) if s is not None},
    }


async def _run_chat(client, judges, pair, sem) -> dict:
    # One A/B orientation per prompt, shared by all judges, so position bias is a
    # constant across judges rather than noise between them.
    chosen_is_a = random.Random(f"ab-{pair['id']}").random() < 0.5
    async with sem:
        results = await asyncio.gather(
            *(judge_chat_pair(client, j, pair, chosen_is_a) for j in judges)
        )
    return {
        "id": pair["id"],
        "domain": "chat",
        "kind": "pairwise",
        "prompt": pair["prompt"],
        "margin": pair.get("margin"),
        "correct": {j.key: bool(r) for j, r in zip(judges, results) if r is not None},
    }


async def calibrate_v2(
    groups_path: str | Path,
    chat_pairs_path: str | Path | None = None,
    config_path: str | None = None,
    limit: int | None = None,
    chat_limit: int | None = None,
    row_concurrency: int = 12,
    max_concurrency: int = 64,
    out_path: Path | None = None,
    resume: bool = True,
    base_urls: dict[str, str] | None = None,
) -> Path:
    cfg = load_config(config_path)
    judges = list(cfg.judge_pool.judges)
    # Injected at runtime for judges we self-host (Modal vLLM endpoint URL)
    for j in judges:
        if base_urls and j.id in base_urls:
            j.base_url = base_urls[j.id]

    with open(groups_path) as f:
        groups = [json.loads(line) for line in f]
    if limit:
        groups = groups[:limit]
    chat_pairs = []
    if chat_pairs_path and Path(chat_pairs_path).exists():
        with open(chat_pairs_path) as f:
            chat_pairs = [json.loads(line) for line in f]
        if chat_limit:
            chat_pairs = chat_pairs[:chat_limit]

    out_path = out_path or ARTIFACTS_DIR / "calibration_v2.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if resume and out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
        groups = [g for g in groups if g["id"] not in done]
        chat_pairs = [p for p in chat_pairs if p["id"] not in done]
        print(f"resuming: {len(done)} rows already done")

    print(f"judges: {[j.key for j in judges]}")
    print(f"to score: {len(groups)} groups + {len(chat_pairs)} chat pairs")

    client = JudgeClient(max_concurrency=max_concurrency)
    sem = asyncio.Semaphore(row_concurrency)
    tasks = [asyncio.create_task(_run_group(client, judges, g, sem)) for g in groups]
    tasks += [asyncio.create_task(_run_chat(client, judges, p, sem)) for p in chat_pairs]

    with open(out_path, "a") as f:
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="calibrating v2"):
            rec = await coro
            f.write(json.dumps(rec) + "\n")
            f.flush()  # survive a mid-run crash; resume skips what's written

    # Usage is tracked per MODEL id, so price the map by model id and total once.
    # Summing per judge would double-count models that appear twice under
    # different rubrics, and self-hosted judges cost GPU credit, not cash.
    prices = {j.id: (j.cost_input, j.cost_output) for j in judges if j.base_url is None}
    print(f"\njudge API spend this run: ${client.usage.cost(prices):.2f}")
    if FAILURES:
        print("failures by (judge, reason):")
        for (k, reason), n in sorted(FAILURES.items(), key=lambda kv: -kv[1]):
            print(f"  {n:5d}  {k:50s} {reason}")

    report(out_path, [j.key for j in judges])
    return out_path


def report(path: str | Path, judge_keys: list[str]) -> dict:
    """Per-judge AUC / BoN / chat accuracy, by domain — the v2 headline table."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    listwise = [r for r in rows if r["kind"] == "listwise"]
    chat = [r for r in rows if r["kind"] == "pairwise"]
    domains = sorted({r["domain"] for r in listwise})

    print(f"\n=== v2 calibration: {len(listwise)} groups, {len(chat)} chat pairs ===")
    header = f"{'judge':46s} {'cov':>5s}"
    for d in domains:
        header += f" {d + '_auc':>9s} {d + '_bon':>9s}"
    header += f" {'chat_acc':>9s}"
    print(header)

    out: dict = {}
    for key in judge_keys:
        line = f"  {key:44s}"
        cov = sum(1 for r in listwise if key in r["scores"]) / max(1, len(listwise))
        line += f" {cov:5.0%}"
        entry: dict = {"coverage": cov}
        for d in domains:
            pairs = [
                (r["scores"][key], r["labels"])
                for r in listwise
                if r["domain"] == d and key in r["scores"]
            ]
            agg = aggregate(pairs) if pairs else {}
            entry[d] = agg
            line += f" {agg.get('auc', float('nan')):9.3f} {agg.get('bon', float('nan')):9.3f}"
        hits = [r["correct"][key] for r in chat if key in r["correct"]]
        if hits:
            entry["chat_accuracy"] = sum(hits) / len(hits)
            line += f" {entry['chat_accuracy']:9.3f}"
        out[key] = entry
        print(line)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default=str(ARTIFACTS_DIR / "mined" / "groups.jsonl"))
    ap.add_argument("--chat-pairs", default=str(ARTIFACTS_DIR / "mined" / "chat_pairs.jsonl"))
    ap.add_argument("--config", default="configs/v2.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chat-limit", type=int, default=None)
    ap.add_argument("--row-concurrency", type=int, default=12)
    args = ap.parse_args()
    asyncio.run(
        calibrate_v2(
            args.groups,
            args.chat_pairs,
            config_path=args.config,
            limit=args.limit,
            chat_limit=args.chat_limit,
            row_concurrency=args.row_concurrency,
        )
    )
