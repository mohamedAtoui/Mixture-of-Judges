"""Router recovers planted judge specialization on synthetic two-topic data."""

from __future__ import annotations

import random

import numpy as np
import pytest

from moj.routing.embed import Embedder
from moj.routing.router import JudgeRouter

MATHY = ["compute the derivative of", "solve for x in the equation", "what is the integral of"]
CODEY = ["write a python function that", "fix this failing unit test for", "refactor this class to"]


def make_data(n: int = 300, seed: int = 0):
    """Two topics; judge_math is right 95% on math / 40% on code, judge_code the reverse."""
    rng = random.Random(seed)
    prompts, labels, topics = [], [], []
    for i in range(n):
        is_math = i % 2 == 0
        stem = rng.choice(MATHY if is_math else CODEY)
        prompts.append(f"{stem} problem number {i} with detail {rng.randint(0, 9999)}")
        topics.append("math" if is_math else "code")
        p_math = 0.95 if is_math else 0.40
        p_code = 0.40 if is_math else 0.95
        labels.append(
            {
                "judge_math": int(rng.random() < p_math),
                "judge_code": int(rng.random() < p_code),
                "judge_meh": int(rng.random() < 0.5),
            }
        )
    return prompts, labels, topics


@pytest.fixture
def embedder(tmp_path):
    # torch-free backend keeps the test fast and portable
    return Embedder("test", backend="hashing", cache_dir=tmp_path / "emb", n_features=256)


def test_recovers_planted_specialization(embedder):
    prompts, labels, topics = make_data(400)
    router = JudgeRouter(
        ["judge_math", "judge_code", "judge_meh"], n_clusters=2, embedder=embedder
    )
    router.fit(prompts, prompts, labels)

    results = router.route_batch(prompts)
    # The right specialist wins on each topic the large majority of the time
    for topic, expected in [("math", "judge_math"), ("code", "judge_code")]:
        picks = [r.judge_id for r, t in zip(results, topics) if t == topic]
        hit_rate = picks.count(expected) / len(picks)
        assert hit_rate > 0.8, f"{topic}: routed to {expected} only {hit_rate:.0%} of the time"

    # Routing must beat every fixed judge on accuracy
    routed_acc = np.mean([lab[r.judge_id] for lab, r in zip(labels, results)])
    for judge in ["judge_math", "judge_code", "judge_meh"]:
        assert routed_acc > np.mean([lab[judge] for lab in labels])


def test_quality_matrix_and_best_per_cluster(embedder):
    prompts, labels, _ = make_data(200)
    router = JudgeRouter(["judge_math", "judge_code", "judge_meh"], 2, embedder=embedder)
    router.fit(prompts, prompts, labels)

    matrix = router.quality_matrix()
    assert set(matrix) == {"judge_math", "judge_code", "judge_meh"}
    assert all(len(v) == 2 for v in matrix.values())
    assert all(0.0 <= x <= 1.0 for v in matrix.values() for x in v)
    # The two clusters specialize to different judges
    assert set(router.best_judge_per_cluster()) == {"judge_math", "judge_code"}


def test_cost_penalty_shifts_choice(embedder):
    prompts, labels, _ = make_data(200)
    judges = ["judge_math", "judge_code", "judge_meh"]
    costs = {"judge_math": 10.0, "judge_code": 10.0, "judge_meh": 0.0}

    cheap = JudgeRouter(judges, 2, embedder=embedder, costs=costs, lambda_cost=1.0)
    cheap.fit(prompts, prompts, labels)
    # A large cost penalty on the specialists makes the free judge win everywhere
    assert set(cheap.best_judge_per_cluster()) == {"judge_meh"}


def test_save_load_roundtrip(embedder, tmp_path):
    prompts, labels, _ = make_data(200)
    router = JudgeRouter(["judge_math", "judge_code", "judge_meh"], 2, embedder=embedder)
    router.fit(prompts, prompts, labels)
    router.save(tmp_path / "ckpt")

    loaded = JudgeRouter.load(tmp_path / "ckpt", embedder=embedder)
    before = [r.judge_id for r in router.route_batch(prompts[:50])]
    after = [r.judge_id for r in loaded.route_batch(prompts[:50])]
    assert before == after
    assert np.allclose(router.error_, loaded.error_)


def test_missing_cluster_data_falls_back_to_global_error(embedder):
    """A judge absent from a cluster's calibration data must not crash routing."""
    prompts, labels, _ = make_data(200)
    for lab in labels[:100]:
        lab.pop("judge_meh", None)  # sparse judge
    router = JudgeRouter(["judge_math", "judge_code", "judge_meh"], 4, embedder=embedder)
    router.fit(prompts, prompts, labels)
    assert np.all(np.isfinite(router.error_))
    assert router.route("solve for x in the equation 3x=9").judge_id in {
        "judge_math",
        "judge_code",
        "judge_meh",
    }
