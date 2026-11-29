"""Judge-based reward functions for GRPO — one per experiment arm.

TRL calls a reward function with a flat list of prompts and completions, where
each prompt repeats once per sampled completion. We regroup by prompt and ask
the judge to score the whole group in ONE listwise call, which is both cheap
(1 call per prompt, not per completion) and well matched to GRPO's
group-relative advantage.

Arms:
  routed    — the fitted JudgeRouter picks one judge per prompt   (1 call)
  ensemble  — mean of every judge in the pool                     (N calls)
  single:ID — one fixed judge for everything                      (1 call)
  random    — a uniformly random judge per prompt                 (1 call)
  verifiable— ground truth only; no judge. Upper-bound reference.

Every judgment is appended to a jsonl log so runs are reproducible and the
cost-quality curve can be rebuilt after the fact.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import numpy as np

from moj.config import ExperimentConfig
from moj.data.ground_truth import code_correct, math_correct
from moj.judges.client import JudgeClient
from moj.judges.rubrics import LISTWISE_MAX_TOKENS, listwise_messages, parse_listwise
from moj.routing.router import JudgeRouter

NEUTRAL = 0.5  # reward used when a judge call or parse fails


def _group(prompts: list[str], completions: list[str]) -> tuple[list[str], list[list[int]]]:
    """Collapse the flat TRL batch into unique prompts + their completion indices."""
    order: list[str] = []
    idx: dict[str, list[int]] = {}
    for i, p in enumerate(prompts):
        if p not in idx:
            idx[p] = []
            order.append(p)
        idx[p].append(i)
    return order, [idx[p] for p in order]


class JudgeReward:
    """Callable reward function; pass to TRL's GRPOTrainer(reward_funcs=[...])."""

    def __init__(
        self,
        mode: str,
        config: ExperimentConfig,
        router: JudgeRouter | None = None,
        client: JudgeClient | None = None,
        log_path: Path | None = None,
        seed: int = 0,
    ):
        self.mode = mode
        # Judges are (model, rubric) pairs, so two entries may share a model id.
        # Keying by `.key` keeps a rubric variant addressable as its own judge.
        self.specs = {j.key: j for j in config.judge_pool.judges}
        self.judges = list(self.specs)
        self.prices = {j.id: (j.cost_input, j.cost_output) for j in config.judge_pool.judges}
        self.router = router
        self.client = client or JudgeClient()
        self.rng = random.Random(seed)
        self.log_path = log_path
        self.n_calls = 0
        if mode == "routed" and router is None:
            raise ValueError("routed mode needs a fitted router")
        if mode.startswith("single:") and mode.split(":", 1)[1] not in self.specs:
            raise ValueError(
                f"unknown judge in mode {mode!r}; pool has {sorted(self.specs)}"
            )
        # TRL reads this attribute when logging per-reward-function metrics
        self.__name__ = f"judge_reward[{mode}]"

    # ---------- judge selection ----------

    def judges_for(self, prompt: str) -> list[str]:
        if self.mode == "ensemble":
            return list(self.judges)
        if self.mode == "routed":
            return [self.router.route(prompt).judge_id]
        if self.mode.startswith("single:"):
            return [self.mode.split(":", 1)[1]]
        if self.mode == "random":
            return [self.rng.choice(self.judges)]
        raise ValueError(f"unsupported mode {self.mode!r}")

    # ---------- scoring ----------

    async def _score_group(self, prompt: str, comps: list[str]) -> tuple[list[float], list[str]]:
        judges = self.judges_for(prompt)
        texts = await asyncio.gather(
            *(
                self.client.complete(
                    self.specs[k].id,
                    listwise_messages(prompt, comps, rubric=self.specs[k].rubric),
                    max_tokens=LISTWISE_MAX_TOKENS,
                    base_url=self.specs[k].base_url,
                )
                for k in judges
            ),
            return_exceptions=True,
        )
        self.n_calls += len(judges)

        per_judge = []
        for text in texts:
            if isinstance(text, Exception):
                continue
            scores = parse_listwise(text, len(comps))
            if scores is not None:
                per_judge.append([s / 10.0 for s in scores])  # 0-10 -> 0-1

        if not per_judge:
            return [NEUTRAL] * len(comps), judges
        return np.mean(per_judge, axis=0).tolist(), judges

    async def _score_batch(self, prompts: list[str], completions: list[str]) -> list[float]:
        uniq, groups = _group(prompts, completions)
        results = await asyncio.gather(
            *(self._score_group(p, [completions[i] for i in g]) for p, g in zip(uniq, groups))
        )
        rewards = [NEUTRAL] * len(completions)
        log_rows = []
        for prompt, group, (scores, judges) in zip(uniq, groups, results):
            for pos, i in enumerate(group):
                rewards[i] = scores[pos]
            log_rows.append({"prompt": prompt[:500], "judges": judges, "scores": scores})
        self._log(log_rows)
        return rewards

    def _log(self, rows: list[dict]) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    def spend(self) -> float:
        return self.client.usage.cost(self.prices)

    def __call__(self, prompts, completions, **kwargs) -> list[float]:
        # Prefer the untemplated question when the dataset carries it, so judges
        # (and the router's embeddings) see the task rather than chat scaffolding.
        prompts = kwargs.get("raw_prompt") or prompts
        prompts = [p if isinstance(p, str) else p[-1]["content"] for p in prompts]
        completions = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        return asyncio.run(self._score_batch(prompts, completions))


class VerifiableReward:
    """Ground-truth reward for math/code — the upper-bound arm, no judge calls.

    `answer` and `tests` arrive as TRL dataset columns, forwarded as kwargs.
    """

    def __init__(self):
        self.__name__ = "verifiable_reward"

    def __call__(self, prompts, completions, **kwargs) -> list[float]:
        completions = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        domains = kwargs.get("domain", ["chat"] * len(completions))
        answers = kwargs.get("answer", [None] * len(completions))
        tests = kwargs.get("tests", [None] * len(completions))
        out = []
        for comp, domain, answer, test in zip(completions, domains, answers, tests):
            if domain == "math" and answer:
                out.append(float(math_correct(comp, answer)))
            elif domain == "code" and test:
                out.append(float(code_correct(comp, test)))
            else:
                out.append(NEUTRAL)  # chat is not verifiable
        return out


def build_reward(mode: str, config: ExperimentConfig, router_path: Path | None, log_path: Path):
    if mode == "verifiable":
        return VerifiableReward()
    router = JudgeRouter.load(router_path) if mode == "routed" else None
    return JudgeReward(mode, config, router=router, log_path=log_path, seed=config.train.seed)
