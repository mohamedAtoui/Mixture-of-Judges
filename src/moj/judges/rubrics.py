"""Judge prompts and output parsers.

Three judgment modes:
- listwise: score all G completions of one prompt in a single call (used as the
  GRPO reward — one call per prompt group).
- pairwise: pick the better of two responses (used for chat calibration against
  UltraFeedback preference labels, and for win-rate eval).
- verdict: is this single response correct? (used for math/code calibration
  against ground truth).
"""

from __future__ import annotations

import json
import re

# GRPO's advantage is reward minus the group mean, so a judge that scores every
# response in a group identically contributes exactly zero gradient. Measured
# with a plain "score 0-10" rubric, only 53% of groups had any spread at all and
# math was at 17% (`modal run modal_app.py::preflight_reward`) — the judge kept
# returning straight 10s or straight 0s. Hence the explicit tie-breaking
# instruction: correctness still dominates the scale, but equally-correct
# responses must still be separated on quality.
LISTWISE_SYSTEM = """You are an expert evaluator. You will be shown a task prompt and {n} candidate responses.

Score each response 0-10:
- 0-3: wrong, incoherent, or fails the task
- 4-6: partially correct, or correct but poorly reasoned or unclear
- 7-8: correct and well reasoned
- 9-10: correct, clearly reasoned, complete and efficient

CRITICAL — you must discriminate between responses. Use the full range and spread the scores out. If several responses reach the same conclusion, rank them against each other on reasoning quality, clarity, completeness and conciseness, and give them DIFFERENT scores. Award identical scores only to responses that are genuinely indistinguishable in quality. Never give every response the same score just because they share an answer.

Respond with ONLY a JSON object mapping response index to score, e.g. {{"1": 7, "2": 3}}."""

# Rubric variant for hypothesis H-B: same model weights, different measurement
# function. v1 found frontier judges fail on the *same* prompts (phi=0.58), and
# the literature says panels of similar models buy ~2 effective votes. If asking
# differently decorrelates a judge from its own default rubric, that is a far
# cheaper source of diversity than adding another model.
LISTWISE_STRICT_SYSTEM = """You are a meticulous adversarial verifier. You will be shown a task prompt and {n} candidate responses. Assume by default that at least one response contains a subtle error — a wrong step that leads to a plausible-looking answer, an unstated assumption, an off-by-one, a missed edge case.

Work the problem yourself first. Then check each response against your own result, verifying the reasoning step by step rather than judging whether the answer looks reasonable.

Score each response 0-10:
- 0-3: the conclusion is wrong, or the reasoning contains an error that invalidates it
- 4-6: the conclusion is right but the reasoning has a gap, an unjustified leap, or an unhandled case
- 7-8: correct and sound, with minor imprecision
- 9-10: correct, rigorous, and complete — every step justified

Be sceptical of confident presentation: fluent, well-formatted reasoning is not evidence of correctness. You must discriminate — give responses DIFFERENT scores, reserving equal scores for genuinely indistinguishable work.

Respond with ONLY a JSON object mapping response index to score, e.g. {{"1": 7, "2": 3}}."""

LISTWISE_RUBRICS = {"default": LISTWISE_SYSTEM, "strict": LISTWISE_STRICT_SYSTEM}

PAIRWISE_SYSTEM = """You are an expert evaluator. You will be shown a task prompt and two responses, A and B. Decide which response is better overall (correctness first, then helpfulness and clarity). Respond with ONLY one letter: A or B."""

VERDICT_SYSTEM = """You are an expert evaluator. You will be shown a task prompt and one response. Decide if the response correctly and adequately solves the task. Respond with ONLY one word: CORRECT or INCORRECT."""


# Reasoning-capable judges spend output tokens thinking before they answer, so a
# tight cap returns content=None rather than a short verdict. Measured: kimi-k2.6
# needs ~2.2k tokens of reasoning before emitting its JSON, and silently returned
# nothing at a 1024 cap. These are caps, not charges — non-reasoning judges still
# emit ~10 tokens and are billed for exactly that — so the ceiling is set high
# enough for the slowest thinker in the pool.
# Measured on 4-completion groups (modal_app.py::judge_preflight): qwen3.6-35b
# spends ~3.9k tokens reasoning before answering and returned nothing at 4096;
# gpt-oss-120b got its JSON cut off mid-write at 8192. These are caps, not
# charges — judges that answer in 20 tokens are billed for 20 — so the ceiling
# is set for the slowest thinker in the pool.
PAIRWISE_MAX_TOKENS = 16384
LISTWISE_MAX_TOKENS = 16384
VERDICT_MAX_TOKENS = 16384


def listwise_messages(prompt: str, completions: list[str], rubric: str = "default") -> list[dict]:
    parts = [f"## Task prompt\n{prompt}\n"]
    for i, c in enumerate(completions, start=1):
        parts.append(f"## Response {i}\n{c}\n")
    system = LISTWISE_RUBRICS[rubric].format(n=len(completions))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(parts)},
    ]


def pairwise_messages(prompt: str, response_a: str, response_b: str) -> list[dict]:
    user = f"## Task prompt\n{prompt}\n\n## Response A\n{response_a}\n\n## Response B\n{response_b}"
    return [
        {"role": "system", "content": PAIRWISE_SYSTEM},
        {"role": "user", "content": user},
    ]


def verdict_messages(prompt: str, response: str) -> list[dict]:
    user = f"## Task prompt\n{prompt}\n\n## Response\n{response}"
    return [
        {"role": "system", "content": VERDICT_SYSTEM},
        {"role": "user", "content": user},
    ]


def parse_listwise(text: str, n: int) -> list[float] | None:
    """Parse {"1": 7, ...} -> [7.0, ...]; None if unusable.

    Accepts a JSON object truncated by the token cap, e.g.
    '{"1": 9, "2": 7, "3": 4, "4": 2' — gpt-oss-120b did exactly this. The
    repair only ever ADDS the closing brace, so it cannot invent a score: if a
    key is missing the strict check below still rejects the response.
    """
    match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    candidates = [match.group(0)] if match else []
    truncated = re.search(r"\{[^{}]*$", text, re.DOTALL)
    if truncated:
        # Drop a trailing partial entry ('..., "4":') before closing the brace
        body = truncated.group(0).rstrip().rstrip(",")
        candidates.append(body + "}")
        candidates.append(re.sub(r",\s*\"?\d*\"?\s*:?\s*$", "", body) + "}")

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            scores = [float(obj[str(i)]) for i in range(1, n + 1)]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if any(s < 0 or s > 10 for s in scores):
            return None
        return scores
    return None


def parse_pairwise(text: str) -> str | None:
    # Take the LAST standalone A/B: a reasoning judge mentions both while
    # deliberating, and its verdict is the final thing it says.
    matches = re.findall(r"\b([AB])\b", text.strip().upper())
    return matches[-1] if matches else None


def parse_verdict(text: str) -> bool | None:
    up = text.strip().upper()
    # "INCORRECT" contains "CORRECT" — check the negative first
    if "INCORRECT" in up:
        return False
    if "CORRECT" in up:
        return True
    return None
