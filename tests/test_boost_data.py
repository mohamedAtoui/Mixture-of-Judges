"""Residual splitting and SFT construction — the leakage-critical parts."""

from __future__ import annotations

import json

import pytest

from moj.boost.residual import split
from moj.boost.sft_data import build, group_to_examples

PARTNER = "openai/gpt-oss-120b"
LABELS = [True, True, False, False]
GOOD = [9.0, 8.0, 2.0, 1.0]
BAD = [1.0, 2.0, 8.0, 9.0]


def write_scores(tmp_path, n_fail=20, n_pass=80):
    rows = []
    for i in range(n_fail):
        rows.append(
            {"id": f"fail{i}", "kind": "listwise", "prompt": f"p{i}", "domain": "math",
             "labels": list(LABELS), "scores": {PARTNER: list(BAD)}}
        )
    for i in range(n_pass):
        rows.append(
            {"id": f"pass{i}", "kind": "listwise", "prompt": f"q{i}", "domain": "math",
             "labels": list(LABELS), "scores": {PARTNER: list(GOOD)}}
        )
    path = tmp_path / "scores.jsonl"
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return path


def read(tmp_path, name):
    with open(tmp_path / "out" / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def test_split_identifies_residual_by_partner_failure(tmp_path):
    stats = split(write_scores(tmp_path), partner=PARTNER, out_dir=tmp_path / "out")
    assert stats["partner_fail_rate"] == pytest.approx(0.20)
    residual = read(tmp_path, "residual_train") + read(tmp_path, "residual_eval")
    assert all(r["id"].startswith("fail") for r in residual)
    assert len(residual) == 20


def test_train_and_eval_never_share_a_prompt(tmp_path):
    split(write_scores(tmp_path), partner=PARTNER, out_dir=tmp_path / "out")
    train = {r["id"] for r in read(tmp_path, "residual_train")} | {
        r["id"] for r in read(tmp_path, "uniform_train")
    }
    ev = {r["id"] for r in read(tmp_path, "residual_eval")} | {
        r["id"] for r in read(tmp_path, "pass_eval")
    }
    assert not (train & ev)


def test_control_arm_matches_treatment_size(tmp_path):
    """Equal training budget is what isolates residual-targeting from generic FT."""
    split(write_scores(tmp_path), partner=PARTNER, out_dir=tmp_path / "out")
    assert len(read(tmp_path, "uniform_train")) == len(read(tmp_path, "residual_train"))


def test_split_is_deterministic(tmp_path):
    p = write_scores(tmp_path)
    a = split(p, partner=PARTNER, out_dir=tmp_path / "out")
    first = [r["id"] for r in read(tmp_path, "residual_eval")]
    b = split(p, partner=PARTNER, out_dir=tmp_path / "out")
    assert a == b
    assert [r["id"] for r in read(tmp_path, "residual_eval")] == first


def test_uniform_control_is_not_all_residual(tmp_path):
    """Control must be drawn from the full mix, else it isn't a control."""
    split(write_scores(tmp_path, n_fail=20, n_pass=200), partner=PARTNER, out_dir=tmp_path / "out")
    uniform = read(tmp_path, "uniform_train")
    assert sum(1 for r in uniform if r["id"].startswith("pass")) > 0


# ---------- SFT construction ----------


def group(gid="g1", n_ok=4, n_bad=4):
    return {
        "id": gid,
        "prompt": "what is 2+2?",
        "completions": [f"ok{i}" for i in range(n_ok)] + [f"bad{i}" for i in range(n_bad)],
        "labels": [True] * n_ok + [False] * n_bad,
    }


def test_sft_targets_score_correct_above_incorrect():
    for ex in group_to_examples(group()):
        target = json.loads(ex["messages"][-1]["content"])
        comps = ex["messages"][1]["content"]
        for pos, score in target.items():
            # find which completion is at this position in the rendered prompt
            marker = f"## Response {pos}\n"
            body = comps.split(marker)[1].split("\n")[0]
            assert (score >= 8) == body.startswith("ok"), f"{body} got {score}"


def test_sft_prompt_never_leaks_ground_truth():
    ex = group_to_examples(group())[0]
    user = ex["messages"][1]["content"].lower()
    for banned in ("label", "correct answer is", "ground truth", "true,", "false,"):
        assert banned not in user


def test_sft_views_are_distinct_but_deterministic():
    a = group_to_examples(group(), n_views=3)
    b = group_to_examples(group(), n_views=3)
    assert [x["messages"] for x in a] == [x["messages"] for x in b]
    rendered = {x["messages"][1]["content"] for x in a}
    assert len(rendered) > 1, "views should differ"


def test_sft_skips_non_discriminative_groups():
    assert group_to_examples(group(n_ok=4, n_bad=0)) == []
    assert group_to_examples(group(n_ok=0, n_bad=4)) == []


def test_build_mixes_replay(tmp_path):
    main = tmp_path / "main.jsonl"
    replay = tmp_path / "replay.jsonl"
    with open(main, "w") as f:
        f.writelines(json.dumps(group(f"m{i}")) + "\n" for i in range(10))
    with open(replay, "w") as f:
        f.writelines(json.dumps(group(f"r{i}")) + "\n" for i in range(50))

    out = build(main, tmp_path / "sft.jsonl", n_views=3, replay_path=replay, replay_frac=0.1)
    with open(out) as f:
        rows = [json.loads(line) for line in f]
    n_replay = sum(1 for r in rows if r["group_id"].startswith("r"))
    assert 0 < n_replay < len(rows) * 0.2
    assert len(rows) > 30
