"""Cheap format check on every judge before the paid calibration run.

In v1, kimi-k2.6 silently returned `content=None` on every call because it spent
its whole token budget reasoning. We only found out after paying for a full run
that then dropped 51% of its rows. This costs a few cents and answers, for each
judge: does it come back at all, is its output parseable, does it actually
discriminate between completions, and how many tokens does it burn (which sets
the real cost of the run)?

Run it whenever the pool, the rubric, or the group size changes.

Usage: python -m moj.judges.preflight --config configs/v2.yaml --n-groups 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from moj.config import ARTIFACTS_DIR, load_config
from moj.judges.calibrate_v2 import subsample_group
from moj.judges.client import JudgeClient
from moj.judges.metrics import within_group_auc
from moj.judges.rubrics import LISTWISE_MAX_TOKENS, listwise_messages, parse_listwise

MIN_PARSE_RATE = 0.8  # below this, fix or replace the judge before spending


async def check_judge(client: JudgeClient, judge, groups: list[dict]) -> dict:
    """Exercise exactly the call the paid run will make — same subsample, same caps."""
    ok, aucs, latencies, errors = 0, [], [], []
    for g in groups:
        comps, labels = subsample_group(g)
        t0 = time.monotonic()
        try:
            text = await client.complete(
                judge.id,
                listwise_messages(g["prompt"], comps, rubric=judge.rubric),
                max_tokens=LISTWISE_MAX_TOKENS,
                base_url=judge.base_url,
                use_cache=False,  # a cached hit would hide a format regression
            )
        except Exception as e:
            errors.append(f"{type(e).__name__}: {str(e)[:80]}")
            continue
        finally:
            latencies.append(time.monotonic() - t0)
        scores = parse_listwise(text, len(comps))
        if scores is None:
            errors.append(f"unparseable: {text[:70]!r}")
            continue
        ok += 1
        auc = within_group_auc(scores, labels)
        if auc is not None:
            aucs.append(auc)
    return {
        "judge": judge.key,
        "parse_rate": ok / len(groups) if groups else 0.0,
        "mean_auc": sum(aucs) / len(aucs) if aucs else float("nan"),
        "mean_latency_s": sum(latencies) / len(latencies) if latencies else float("nan"),
        "errors": errors[:3],
    }


async def preflight(
    groups_path: str | Path,
    config_path: str | None = None,
    n_groups: int = 3,
    base_urls: dict[str, str] | None = None,
) -> dict:
    cfg = load_config(config_path)
    judges = list(cfg.judge_pool.judges)
    for j in judges:
        if base_urls and j.id in base_urls:
            j.base_url = base_urls[j.id]

    with open(groups_path) as f:
        groups = [json.loads(line) for line in f][:n_groups]
    if not groups:
        raise SystemExit(f"no groups in {groups_path}")

    client = JudgeClient(max_concurrency=16)
    results = await asyncio.gather(*(check_judge(client, j, groups) for j in judges))

    print(f"\n=== judge preflight on {len(groups)} groups ===")
    print(f"{'judge':46s} {'parse':>6s} {'auc':>6s} {'lat_s':>7s}  notes")
    failing = []
    for r in results:
        flag = "" if r["parse_rate"] >= MIN_PARSE_RATE else "  <-- FAILING"
        if flag:
            failing.append(r["judge"])
        print(
            f"  {r['judge']:44s} {r['parse_rate']:6.0%} {r['mean_auc']:6.2f} "
            f"{r['mean_latency_s']:7.1f}{flag}"
        )
        for e in r["errors"]:
            print(f"      {e}")

    prices = {j.id: (j.cost_input, j.cost_output) for j in judges if j.base_url is None}
    spend = client.usage.cost(prices)
    per_call = spend / max(1, len(groups) * len(judges))
    print(f"\npreflight spend ${spend:.3f} (~${per_call:.4f}/call)")
    print(f"projected full run of N groups: ${per_call * len(judges):.3f} x N")
    if failing:
        print(f"\nFIX BEFORE PAYING: {failing}")
    else:
        print("\nall judges parse — safe to run calibration")

    out = {"results": results, "spend": spend, "per_call": per_call, "failing": failing}
    (ARTIFACTS_DIR / "preflight_v2.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default=str(ARTIFACTS_DIR / "mined" / "groups.jsonl"))
    ap.add_argument("--config", default="configs/v2.yaml")
    ap.add_argument("--n-groups", type=int, default=3)
    args = ap.parse_args()
    asyncio.run(preflight(args.groups, args.config, args.n_groups))
