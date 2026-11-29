"""Measure per-prompt judge quality — the training signal for the judge router.

For every calibration prompt we ask each judge exactly one question, in the same
mode the judge will be used during RL, and score it against ground truth:

- math/code: the judge scores the base policy's completions listwise (0-10). We
  binarize at `score_threshold` into predicted-correct, and the judge earns a 1
  on that prompt only if it matches verified ground truth on every completion.
- chat: the judge picks the better of UltraFeedback's chosen/rejected pair
  (A/B order randomized per prompt to cancel position bias). It earns a 1 if it
  picks `chosen`.

Output: jsonl rows {id, prompt, domain, targets: {judge_id: 0|1}} — directly
loadable as a Nordlys calibration Dataset (which requires 0/1 targets and dense
coverage of every judge on every row).

Usage:
  python -m moj.judges.calibrate --completions artifacts/completions/router_val__*.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from moj.config import ARTIFACTS_DIR, load_config
from moj.data.generate import load_completions
from moj.data.ground_truth import code_correct, math_correct
from moj.judges.client import JudgeClient
from moj.judges.rubrics import (
    LISTWISE_MAX_TOKENS,
    PAIRWISE_MAX_TOKENS,
    listwise_messages,
    pairwise_messages,
    parse_listwise,
    parse_pairwise,
)


def ground_truth_flags(row: dict) -> list[bool] | None:
    """Verified correctness of each stored completion; None for non-verifiable rows."""
    comps = row.get("completions") or []
    if row["domain"] == "math":
        return [math_correct(c, row["answer"]) for c in comps]
    if row["domain"] == "code":
        return [code_correct(c, row["tests"]) for c in comps]
    return None


FAILURES: Counter = Counter()  # (judge, reason) -> count, for the end-of-run report


async def _judge_row(
    client: JudgeClient,
    judge: str,
    row: dict,
    gt: list[bool] | None,
    score_threshold: float,
    rng: random.Random,
) -> tuple[int | None, float | None]:
    """Return (binary label, raw agreement fraction) for one judge on one prompt.

    Any failure — API error, empty completion, unparseable verdict — degrades to
    (None, None) so one flaky judge can't abort a calibration run that has
    already paid for thousands of calls. Each failure is tallied in FAILURES so a
    systematic problem (rate limits, a model that never parses) is visible rather
    than silently halving the dataset.
    """
    if row["domain"] == "chat":
        # Randomize which side `chosen` appears on, per prompt but stable across judges
        chosen_is_a = rng.random() < 0.5
        a, b = (
            (row["chosen"], row["rejected"]) if chosen_is_a else (row["rejected"], row["chosen"])
        )
        try:
            text = await client.complete(
                judge, pairwise_messages(row["prompt"], a, b), max_tokens=PAIRWISE_MAX_TOKENS
            )
        except Exception as e:
            FAILURES[(judge, type(e).__name__)] += 1
            return None, None
        pick = parse_pairwise(text)
        if pick is None:
            FAILURES[(judge, "unparseable")] += 1
            return None, None
        correct = (pick == "A") == chosen_is_a
        return int(correct), float(correct)

    if not gt:
        FAILURES[(judge, "no_ground_truth")] += 1
        return None, None
    comps = row["completions"]
    try:
        text = await client.complete(
            judge, listwise_messages(row["prompt"], comps), max_tokens=LISTWISE_MAX_TOKENS
        )
    except Exception as e:
        FAILURES[(judge, type(e).__name__)] += 1
        return None, None
    scores = parse_listwise(text, len(comps))
    if scores is None:
        FAILURES[(judge, "unparseable")] += 1
        return None, None
    predicted = [s >= score_threshold for s in scores]
    agree = sum(p == g for p, g in zip(predicted, gt)) / len(gt)
    return int(agree == 1.0), agree


async def _process_row(
    client: JudgeClient,
    row: dict,
    judges: list[str],
    score_threshold: float,
    sem: asyncio.Semaphore,
    min_judges: int,
) -> dict | None:
    """All judges on one prompt.

    Kept when at least `min_judges` responded — our router estimates per-cluster
    error per judge independently and falls back to a judge's global error where
    it has no data, so an occasional gap costs far less than dropping the prompt.
    """
    async with sem:
        gt = ground_truth_flags(row)
        # Same A/B order for every judge on a given prompt -> fair comparison
        rng = random.Random(hash(row["id"]) & 0xFFFFFFFF)
        results = await asyncio.gather(
            *(
                _judge_row(client, j, row, gt, score_threshold, random.Random(rng.random()))
                for j in judges
            )
        )
    targets = {j: lab for j, (lab, _) in zip(judges, results) if lab is not None}
    if len(targets) < min_judges:
        return None
    return {
        "id": row["id"],
        "input": row["prompt"],
        "domain": row["domain"],
        "targets": targets,
        "missing_judges": [j for j in judges if j not in targets],
        "raw_agreement": {j: frac for j, (_, frac) in zip(judges, results) if frac is not None},
        "gt": gt,
    }


async def calibrate(
    completions_path: str | Path,
    config_path: str | None = None,
    score_threshold: float = 6.0,
    limit: int | None = None,
    out_path: Path | None = None,
    row_concurrency: int = 24,
    max_concurrency: int = 96,
    resume: bool = True,
    min_judges: int | None = None,
) -> Path:
    """Judge every prompt with every judge, concurrently.

    Rows are processed in parallel (not one at a time) — a sequential loop waits
    on the slowest judge for every single prompt, which put a 1k-row run at 5+
    hours. Results are appended as they complete, and `resume` skips prompt ids
    already present in the output, so an interrupted run costs nothing to retry.
    """
    cfg = load_config(config_path)
    judges = [j.id for j in cfg.judge_pool.judges]
    # Default: tolerate one judge dropping out on a given prompt
    min_judges = min_judges if min_judges is not None else max(1, len(judges) - 1)
    rows = load_completions(completions_path)
    if limit:
        rows = rows[:limit]

    out_path = out_path or ARTIFACTS_DIR / "calibration.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if resume and out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
        rows = [r for r in rows if r["id"] not in done_ids]
        print(f"resuming: {len(done_ids)} rows already calibrated, {len(rows)} to go")

    client = JudgeClient(max_concurrency=max_concurrency)
    sem = asyncio.Semaphore(row_concurrency)
    done = dropped = 0

    tasks = [
        asyncio.create_task(_process_row(client, r, judges, score_threshold, sem, min_judges))
        for r in rows
    ]
    with open(out_path, "a") as f:
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="calibrating"):
            rec = await coro
            if rec is None:
                dropped += 1
                continue
            f.write(json.dumps(rec) + "\n")
            f.flush()  # survive a mid-run crash
            done += 1

    prices = {j.id: (j.cost_input, j.cost_output) for j in cfg.judge_pool.judges}
    print(f"\nwrote {done} new rows -> {out_path} ({dropped} dropped, {len(done_ids)} pre-existing)")
    print(f"judge API spend this run: ${client.usage.cost(prices):.2f}")

    if FAILURES:
        print("\nfailures by (judge, reason):")
        for (j, reason), n in sorted(FAILURES.items(), key=lambda kv: -kv[1]):
            print(f"  {n:6d}  {j:40s} {reason}")

    with open(out_path) as f:
        all_rows = [json.loads(line) for line in f]
    print(f"\ntotal calibrated rows: {len(all_rows)}")
    print(f"{'judge':40s} {'coverage':>9s}  accuracy by domain")
    for j in judges:
        labels = [r["targets"][j] for r in all_rows if j in r["targets"]]
        cov = len(labels) / max(1, len(all_rows))
        if cov < 0.9:
            print(f"  WARNING: {j} answered only {cov:.0%} of prompts")
        if labels:
            doms = []
            for d in ("math", "code", "chat"):
                vals = [r["targets"][j] for r in all_rows if r["domain"] == d and j in r["targets"]]
                doms.append(f"{d}={sum(vals) / len(vals):.2f}" if vals else f"{d}=  - ")
            print(
                f"  {j:40s} {cov:8.0%}  overall={sum(labels) / len(labels):.3f}   "
                + "  ".join(doms)
            )
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--completions", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--score-threshold", type=float, default=6.0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    asyncio.run(
        calibrate(
            args.completions,
            config_path=args.config,
            score_threshold=args.score_threshold,
            limit=args.limit,
        )
    )
