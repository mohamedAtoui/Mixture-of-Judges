"""Replay a fixed majority panel against a calibration-selected individual judge."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np


def load_evidence(directory: Path) -> tuple[list[dict], list[str]]:
    manifest = json.loads((directory / "manifest.json").read_text())
    records = [json.loads(line) for line in (directory / "selected.jsonl").read_text().splitlines()]
    raw = (directory / "selected.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["dataset"]["sha256"]:
        raise ValueError("Selected dataset checksum mismatch")
    ids = [row["id"] for row in records]
    table = {
        row["id"]: {"id": row["id"], "expected": row["better"], "choices": {}} for row in records
    }
    judges = sorted(manifest["runs"])
    for judge in judges:
        entry = manifest["runs"][judge]
        blob = (directory / entry["artifact"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {judge}")
        run = json.loads(gzip.decompress(blob))
        rows = run["experiments"]["baseline"]["rows"]
        if [row["id"] for row in rows] != ids or len(set(ids)) != len(ids):
            raise ValueError("Judge rows must have the same unique ordered IDs")
        for row in rows:
            if row["expected"] != table[row["id"]]["expected"]:
                raise ValueError("Labels differ between runs")
            table[row["id"]]["choices"][judge] = row["choice"] if row["valid"] else None
    return [table[key] for key in ids], judges


def majority(choices: list[str | None]) -> str | None:
    counts = Counter(value for value in choices if value in ("a", "b"))
    for choice, count in counts.items():
        if count > len(choices) / 2:
            return choice
    return None  # invalids abstain; a strict majority of the full panel is required


def phi(left: list[bool], right: list[bool]) -> float | None:
    if len(left) != len(right):
        raise ValueError("Error vectors must align")
    n = len(left)
    a, b = sum(left), sum(right)
    denominator = math.sqrt(a * (n - a) * b * (n - b))
    return (
        (n * sum(x and y for x, y in zip(left, right)) - a * b) / denominator
        if denominator
        else None
    )


def compare(
    rows: list[dict], judges: list[str], seed=42, calibration_size=50, bootstrap_repetitions=10000
) -> dict:
    if bootstrap_repetitions <= 0:
        raise ValueError("Bootstrap repetitions must be positive")
    if not 0 < calibration_size < len(rows):
        raise ValueError("Need nonempty calibration and evaluation splits")
    if not judges or len(set(judges)) != len(judges):
        raise ValueError("Judge IDs must be nonempty and unique")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Example IDs must be unique")
    ordered = sorted(rows, key=lambda row: row["id"])
    random.Random(seed).shuffle(ordered)
    calibration, evaluation = ordered[:calibration_size], ordered[calibration_size:]
    for row in rows:
        if (
            set(row["choices"]) != set(judges)
            or row["expected"] not in ("a", "b")
            or any(choice not in ("a", "b", None) for choice in row["choices"].values())
        ):
            raise ValueError("Every example needs the same judge pool and a valid label")
    hits = lambda row, judge: row["choices"][judge] == row["expected"]
    calibration_hits = {judge: sum(hits(row, judge) for row in calibration) for judge in judges}
    selected = min(judges, key=lambda judge: (-calibration_hits[judge], judge))
    individual = {judge: [hits(row, judge) for row in evaluation] for judge in judges}
    votes = [majority([row["choices"][judge] for judge in judges]) for row in evaluation]
    panel = np.array([vote == row["expected"] for row, vote in zip(evaluation, votes)], dtype=float)
    fixed = np.array(individual[selected], dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(evaluation), size=(bootstrap_repetitions, len(evaluation)))
    delta = (panel[indices] - fixed[indices]).mean(axis=1)
    correlations = {
        f"{a} / {b}": phi([not x for x in individual[a]], [not x for x in individual[b]])
        for a, b in itertools.combinations(judges, 2)
    }
    defined = [value for value in correlations.values() if value is not None]
    n = len(evaluation)
    return {
        "seed": seed,
        "calibration_ids": [row["id"] for row in calibration],
        "evaluation_ids": [row["id"] for row in evaluation],
        "n_calibration": len(calibration),
        "n_evaluation": n,
        "selected_judge": selected,
        "calibration_correct": calibration_hits,
        "single_correct": int(fixed.sum()),
        "single_accuracy": float(fixed.mean()),
        "panel_correct": int(panel.sum()),
        "panel_accuracy": float(panel.mean()),
        "panel_valid": sum(vote is not None for vote in votes),
        "accuracy_difference": float((panel - fixed).mean()),
        "difference_ci95": np.percentile(delta, [2.5, 97.5], method="linear").tolist(),
        "per_judge": {
            judge: {"correct": sum(values), "n": n, "accuracy": sum(values) / n}
            for judge, values in individual.items()
        },
        "error_correlation": correlations,
        # fsum is stable across the Python 3.11/3.12 float-sum implementation change.
        "mean_defined_error_correlation": math.fsum(defined) / len(defined) if defined else None,
        "single_requests": n,
        "panel_requests": n * len(judges),
        "request_multiplier": len(judges),
        "measured_cost_usd": None,
        "cost_note": "Historical self-hosted GPU cost and per-decision token cost were not measured.",
        "policy": "Strict majority of all judges; invalids abstain, ties count as failed decisions.",
        "selection": "Highest calibration accuracy, ties broken by judge ID; evaluation labels are not used for selection.",
        "bootstrap_repetitions": bootstrap_repetitions,
        "rows": [
            {
                "id": row["id"],
                "expected": row["expected"],
                "choices": row["choices"],
                "panel_choice": vote,
                "single_choice": row["choices"][selected],
            }
            for row, vote in zip(evaluation, votes)
        ],
    }


def markdown(result: dict) -> str:
    n = result["n_evaluation"]
    low, high = result["difference_ci95"]
    return "\n".join(
        [
            "# Pairwise panel replay",
            "",
            "Replay of saved JudgeAudit verdicts, not a new inference or RL-training experiment.",
            "",
            (
                f"Selected judge: `{result['selected_judge']}` on {result['n_calibration']} calibration examples; "
                f"{n} disjoint evaluation examples, seed {result['seed']}."
            ),
            "",
            "| method | correct / all evaluation cases | required fresh decisions |",
            "| --- | --- | --- |",
            f"| Selected individual | {result['single_correct']}/{n} ({result['single_accuracy']:.1%}) | {result['single_requests']} |",
            f"| Six-judge majority | {result['panel_correct']}/{n} ({result['panel_accuracy']:.1%}) | {result['panel_requests']} |",
            "",
            f"Difference: {result['accuracy_difference']:+.1%}; paired bootstrap 95% interval [{low:+.1%}, {high:+.1%}].",
            "",
            f"Panel coverage: {result['panel_valid']}/{n}. {result['policy']}",
            "",
            (
                f"Mean defined pairwise error correlation: {result['mean_defined_error_correlation']:.3f}. "
                "Undefined constant-vector correlations remain null in the JSON."
            ),
            "",
            (
                f"Cost: **not measured**. The panel requires {result['request_multiplier']}× as many decision calls. "
                "This does not imply the same token, monetary or latency multiplier."
            ),
            "",
            "## Limits",
            "",
            "- The protocol was added after the historical verdicts existed; this is exploratory retrospective analysis, not a preregistered confirmation.",
            "- Selection uses calibration only. The full evaluation per-judge table is descriptive and must not be used to retune the selection.",
            "- Bootstrap resamples evaluation examples together across all judges, with the selected individual held fixed. It omits selection uncertainty and shared-source dependence.",
            "- Invalid replies count as errors for individual accuracy and as abstentions in voting. Correlations include invalid-decision failures.",
            "- Exact historical model commits and upstream dataset revision were not recorded; frozen data and raw-response hashes are supplied.",
            "- This evaluates pairwise labels, not reward quality after policy training. The routing/training modules require separate experiments.",
            "",
            (
                "Source: [JudgeAudit](https://github.com/mohamedAtoui/llm-judge-audit/tree/35bb93d/evidence/six-judges); "
                "[JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench), MIT."
            ),
            "",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence/judgebench"))
    parser.add_argument("--out", type=Path, default=Path("docs/pairwise-panel.json"))
    args = parser.parse_args()
    result = compare(*load_evidence(args.evidence))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    args.out.with_suffix(".md").write_text(markdown(result))


if __name__ == "__main__":
    main()
