"""v2 calibration: balanced subsampling and judge identity."""

from __future__ import annotations

from moj.config import JudgeSpec
from moj.judges.calibrate_v2 import subsample_group


def group(n_ok: int, n_bad: int, gid: str = "g1") -> dict:
    comps = [f"ok{i}" for i in range(n_ok)] + [f"bad{i}" for i in range(n_bad)]
    labels = [True] * n_ok + [False] * n_bad
    return {"id": gid, "domain": "math", "prompt": "p", "completions": comps, "labels": labels}


def test_subsample_is_balanced_and_sized():
    comps, labels = subsample_group(group(4, 4), k=4)
    assert len(comps) == len(labels) == 4
    assert sum(labels) == 2, "should show two correct and two incorrect"


def test_subsample_keeps_labels_attached_to_their_completions():
    comps, labels = subsample_group(group(4, 4), k=4)
    for c, ok in zip(comps, labels):
        assert ok == c.startswith("ok"), "subsample desynced labels from completions"


def test_subsample_is_deterministic_per_group_but_varies_across_groups():
    a = subsample_group(group(4, 4, "g1"), k=4)
    b = subsample_group(group(4, 4, "g1"), k=4)
    assert a == b, "every judge must see the identical subsample"
    c = subsample_group(group(4, 4, "g2"), k=4)
    assert c[0] != a[0] or c[1] != a[1]


def test_subsample_handles_lopsided_groups():
    """1 correct / 7 incorrect still yields a usable, discriminative subsample."""
    comps, labels = subsample_group(group(1, 7), k=4)
    assert len(comps) == 4
    assert 0 < sum(labels) < 4, "must keep at least one of each class"


def test_subsample_smaller_than_k_returns_what_exists():
    comps, labels = subsample_group(group(1, 1), k=4)
    assert len(comps) == len(labels) == 2
    assert sum(labels) == 1


def test_judge_key_distinguishes_rubric_variants():
    plain = JudgeSpec(id="qwen/x", cost_input=1, cost_output=1)
    strict = JudgeSpec(id="qwen/x", cost_input=1, cost_output=1, rubric="strict")
    assert plain.key == "qwen/x"
    assert strict.key == "qwen/x#strict"
    assert plain.key != strict.key, "same weights, different measurement -> different judge"
