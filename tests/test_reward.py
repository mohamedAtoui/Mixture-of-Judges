"""Reward functions: judge selection per arm, grouping, and failure handling."""

from __future__ import annotations

import pytest

from moj.config import (
    DataConfig,
    ExperimentConfig,
    JudgePoolConfig,
    JudgeSpec,
    RouterConfig,
    TrainConfig,
)
from moj.judges.rubrics import parse_listwise, parse_pairwise, parse_verdict
from moj.routing.embed import Embedder
from moj.routing.router import JudgeRouter
from moj.training.reward import JudgeReward, VerifiableReward, _group

JUDGES = ["judge_a", "judge_b", "judge_c"]


class FakeClient:
    """Stands in for the OpenRouter client; records calls, returns canned scores."""

    def __init__(self, scores_by_judge=None, fail_judges=()):
        self.calls = []
        self.scores_by_judge = scores_by_judge or {}
        self.fail_judges = set(fail_judges)

        class _Usage:
            def cost(self, prices):
                return 0.0

        self.usage = _Usage()

    async def complete(
        self,
        model,
        messages,
        temperature=0.0,
        max_tokens=1024,
        use_cache=True,
        base_url=None,
    ):
        self.calls.append(model)
        if model in self.fail_judges:
            raise RuntimeError("judge unavailable")
        scores = self.scores_by_judge.get(model, [5.0, 5.0])
        body = ", ".join(f'"{i + 1}": {s}' for i, s in enumerate(scores))
        return "{" + body + "}"


def make_config() -> ExperimentConfig:
    return ExperimentConfig(
        judge_pool=JudgePoolConfig(
            judges=[JudgeSpec(id=j, cost_input=1.0, cost_output=1.0) for j in JUDGES],
            held_out_evaluator="held_out",
        ),
        data=DataConfig(),
        router=RouterConfig(),
        train=TrainConfig(),
    )


@pytest.fixture
def fitted_router(tmp_path):
    """judge_a specialises on 'math ...' prompts, judge_b on 'code ...'."""
    embedder = Embedder("test", backend="hashing", cache_dir=tmp_path / "e", n_features=128)
    prompts, labels = [], []
    for i in range(120):
        is_math = i % 2 == 0
        prompts.append(("math derivative problem " if is_math else "code python function ") + str(i))
        labels.append(
            {
                "judge_a": int(is_math),
                "judge_b": int(not is_math),
                "judge_c": 0,
            }
        )
    return JudgeRouter(JUDGES, n_clusters=2, embedder=embedder).fit(prompts, prompts, labels)


def test_group_collapses_repeated_prompts():
    prompts = ["p1", "p1", "p2", "p2"]
    uniq, groups = _group(prompts, ["a", "b", "c", "d"])
    assert uniq == ["p1", "p2"]
    assert groups == [[0, 1], [2, 3]]


def test_ensemble_calls_every_judge_once_per_prompt():
    client = FakeClient()
    reward = JudgeReward("ensemble", make_config(), client=client)
    out = reward(["p1", "p1"], ["c1", "c2"])
    assert len(out) == 2
    assert sorted(client.calls) == sorted(JUDGES)  # one call per judge, not per completion


def test_routed_makes_one_call_and_picks_the_specialist(fitted_router):
    client = FakeClient()
    reward = JudgeReward("routed", make_config(), router=fitted_router, client=client)
    reward(["math derivative problem 999"] * 2, ["c1", "c2"])
    assert len(client.calls) == 1
    assert client.calls[0] == "judge_a"

    client.calls.clear()
    reward(["code python function 999"] * 2, ["c1", "c2"])
    assert client.calls == ["judge_b"]


def test_single_mode_pins_one_judge_and_rejects_unknown():
    client = FakeClient()
    reward = JudgeReward("single:judge_c", make_config(), client=client)
    reward(["p"] * 2, ["c1", "c2"])
    assert client.calls == ["judge_c"]

    with pytest.raises(ValueError):
        JudgeReward("single:nonexistent", make_config(), client=FakeClient())


def test_scores_are_scaled_and_ensemble_averages():
    client = FakeClient(scores_by_judge={"judge_a": [10, 0], "judge_b": [10, 0], "judge_c": [4, 2]})
    reward = JudgeReward("ensemble", make_config(), client=client)
    out = reward(["p", "p"], ["good", "bad"])
    assert out[0] == pytest.approx((1.0 + 1.0 + 0.4) / 3)
    assert out[1] == pytest.approx((0.0 + 0.0 + 0.2) / 3)


def test_failed_judge_falls_back_to_neutral_without_crashing():
    client = FakeClient(fail_judges={"judge_a"})
    reward = JudgeReward("single:judge_a", make_config(), client=client)
    assert reward(["p", "p"], ["c1", "c2"]) == [0.5, 0.5]


def test_ensemble_survives_partial_judge_failure():
    client = FakeClient(scores_by_judge={"judge_b": [8, 2], "judge_c": [8, 2]}, fail_judges={"judge_a"})
    reward = JudgeReward("ensemble", make_config(), client=client)
    out = reward(["p", "p"], ["c1", "c2"])
    assert out == [pytest.approx(0.8), pytest.approx(0.2)]


def test_verifiable_reward_uses_ground_truth():
    reward = VerifiableReward()
    out = reward(
        ["q", "q"],
        ["the answer is \\boxed{42}", "the answer is \\boxed{7}"],
        domain=["math", "math"],
        answer=["42", "42"],
    )
    assert out == [1.0, 0.0]


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"1": 8, "2": 3}', [8.0, 3.0]),
        ('here you go:\n{"1": 10, "2": 0}\nthanks', [10.0, 0.0]),
        ('{"1": 8}', None),          # missing an index
        ('{"1": 88, "2": 3}', None),  # out of range
        ("no json here", None),
    ],
)
def test_parse_listwise(text, expected):
    assert parse_listwise(text, 2) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        # gpt-oss-120b really returned this: valid JSON cut off at the token cap
        ('{"1": 9, "2": 7, "3": 4, "4": 2', [9.0, 7.0, 4.0, 2.0]),
        ('{"1": 9, "2": 7, "3": 4, "4": 2,', [9.0, 7.0, 4.0, 2.0]),
        # Truncated before the 4th score exists — must NOT be invented
        ('{"1": 9, "2": 7, "3": 4, "4":', None),
        ('{"1": 9, "2": 7, "3": 4', None),
    ],
)
def test_parse_listwise_repairs_truncation_without_inventing_scores(text, expected):
    assert parse_listwise(text, 4) == expected


def test_parse_verdict_handles_incorrect_prefix():
    assert parse_verdict("INCORRECT") is False
    assert parse_verdict("CORRECT") is True
    assert parse_verdict("hmm") is None


def test_parse_pairwise():
    assert parse_pairwise("A") == "A"
    assert parse_pairwise("I prefer B overall") == "B"
    assert parse_pairwise("neither") is None


def test_parse_pairwise_takes_the_final_verdict():
    """Reasoning judges weigh both options aloud; the verdict is the last letter."""
    assert parse_pairwise("A is concise but B is correct, so the winner is B") == "B"
    assert parse_pairwise("Response B has an error. Response A is right.\n\nA") == "A"
