"""Turn ground-truth-labelled groups into SFT examples for a judge trainee.

Each example is the exact task the judge performs at eval time: the listwise
scoring prompt over a 4-completion subsample, with a target JSON scoring
correct completions high and incorrect ones low. The labels come from unit
tests / answer matching, NOT from another LLM's opinions — which is the
difference between this and the fine-tuned judges that are known to collapse
out-of-distribution (arXiv 2403.02839): those distilled GPT-4's judgments; we
supervise on mechanical truth.

Augmentation: each 8-completion group yields several distinct 4-subsamples
(different completions, different order), multiplying scarce residual groups
into enough SFT rows without repeating any exact example.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from moj.judges.rubrics import listwise_messages

# Target scores: unambiguous separation with mild jitter so the trainee learns
# "separate the classes", not "output the constant 9".
CORRECT_SCORES = [8, 9, 10]
WRONG_SCORES = [1, 2, 3]


def group_to_examples(group: dict, n_views: int = 3, k: int = 4) -> list[dict]:
    comps, labels = group["completions"], group["labels"]
    idx_ok = [i for i, ok in enumerate(labels) if ok]
    idx_bad = [i for i, ok in enumerate(labels) if not ok]
    if not idx_ok or not idx_bad:
        return []
    out = []
    for view in range(n_views):
        rng = random.Random(f"sft-{group['id']}-{view}")
        rng.shuffle(idx_ok)
        rng.shuffle(idx_bad)
        # Balanced first, then backfill from whichever side has spare items, so
        # every example has exactly k responses — the same shape the judge sees
        # at eval time (see calibrate_v2.subsample_group). Groups with only one
        # wrong completion would otherwise yield 3-item examples and teach the
        # trainee a format it is never asked for.
        take_ok = idx_ok[: min(len(idx_ok), max(1, k // 2))]
        take_bad = idx_bad[: k - len(take_ok)]
        if len(take_ok) + len(take_bad) < k:
            take_ok += idx_ok[len(take_ok) : len(take_ok) + k - len(take_ok) - len(take_bad)]
        take = take_ok + take_bad
        rng.shuffle(take)
        chosen_comps = [comps[i] for i in take]
        target = {
            str(pos + 1): rng.choice(CORRECT_SCORES if labels[i] else WRONG_SCORES)
            for pos, i in enumerate(take)
        }
        messages = listwise_messages(group["prompt"], chosen_comps)
        out.append(
            {
                "messages": messages + [{"role": "assistant", "content": json.dumps(target)}],
                "group_id": group["id"],
            }
        )
    return out


def build(
    groups_path: str | Path,
    out_path: Path,
    n_views: int = 3,
    replay_path: str | Path | None = None,
    replay_frac: float = 0.1,
    seed: int = 0,
    cap: int | None = None,
) -> Path:
    """SFT dataset from one group file, optionally mixing in replay groups.

    The replay mix (default 10% partner-pass groups) stops the residual-trained
    judge from collapsing into "score everything low" — residual groups are
    hard by construction, and a model trained only on them never sees what an
    ordinarily-separable group looks like.
    """
    with open(groups_path) as f:
        groups = [json.loads(line) for line in f]
    examples = [ex for g in groups for ex in group_to_examples(g, n_views=n_views)]

    if replay_path and Path(replay_path).exists():
        with open(replay_path) as f:
            replay_groups = [json.loads(line) for line in f]
        rng = random.Random(seed)
        rng.shuffle(replay_groups)
        n_replay = int(len(examples) * replay_frac / max(1e-9, 1 - replay_frac))
        replay_ex = [ex for g in replay_groups for ex in group_to_examples(g, n_views=1)]
        examples += replay_ex[:n_replay]

    rng = random.Random(seed)
    rng.shuffle(examples)
    if cap:
        # Equal training budget across arms is the whole point of the control;
        # the replay mix would otherwise give the residual arm ~10% more steps.
        examples = examples[:cap]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.writelines(json.dumps(ex) + "\n" for ex in examples)
    print(f"wrote {len(examples)} SFT examples -> {out_path}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--n-views", type=int, default=3)
    ap.add_argument("--cap", type=int, default=None)
    args = ap.parse_args()
    build(args.groups, Path(args.out), n_views=args.n_views, replay_path=args.replay, cap=args.cap)
