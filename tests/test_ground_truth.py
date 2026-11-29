"""Ground-truth graders for the verifiable domains."""

from __future__ import annotations

import pytest

from moj.data.ground_truth import code_correct, extract_code, extract_final_answer, math_correct


@pytest.mark.parametrize(
    "text,expected",
    [
        ("so the result is \\boxed{42}", "42"),
        ("first \\boxed{1} then \\boxed{2}", "2"),  # last boxed wins
        ("reasoning...\n#### 18", "18"),
        ("The final answer is 3.5", "3.5"),
        ("no markers, just 7 and then 99", "99"),
    ],
)
def test_extract_final_answer(text, expected):
    assert extract_final_answer(text) == expected


@pytest.mark.parametrize(
    "response,reference,expected",
    [
        ("\\boxed{42}", "42", True),
        ("\\boxed{42}", "43", False),
        ("\\boxed{1,000}", "1000", True),      # thousands separator
        ("\\boxed{3.0}", "3", True),           # numeric equality
        ("the answer is 18", "#### 18", True),  # GSM8K-style reference
        ("\\boxed{x+1}", "\\boxed{x+1}", True),  # symbolic, string compare
    ],
)
def test_math_correct(response, reference, expected):
    assert math_correct(response, reference) is expected


def test_extract_code_prefers_last_block():
    text = "```python\nfirst = 1\n```\nthen\n```python\nsecond = 2\n```"
    assert "second = 2" in extract_code(text)
    assert "first" not in extract_code(text)


def test_code_correct_passes_and_fails():
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    tests = ["assert add(2, 3) == 5"]
    assert code_correct(good, tests) is True
    assert code_correct(bad, tests) is False


def test_code_correct_survives_syntax_error_and_timeout():
    assert code_correct("```python\ndef broken(:\n```", ["assert True"]) is False
    looping = "```python\nwhile True:\n    pass\n```"
    assert code_correct(looping, ["assert True"], timeout=2.0) is False
