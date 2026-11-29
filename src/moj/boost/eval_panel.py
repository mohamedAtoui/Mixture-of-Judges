"""Score eval groups with a local trainee judge, then measure the panel.

The trainee runs as a batch vLLM job inside the Modal function rather than a
served endpoint: every eval group is known up front, so batching is both faster
and cheaper than standing up a server and issuing thousands of HTTP calls.

Outputs, per arm and per eval set:
  - trainee solo AUC (is it any good alone?)
  - phi(trainee, partner) and Kish effective votes (did diversity increase?)
  - panel AUC from averaged scores (is the pair better than the partner?)
  - beta with Clopper-Pearson CI (did the co-failure ceiling move?)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from moj.boost.panel import co_failure, effective_votes, panel_auc, solo_auc
from moj.config import ARTIFACTS_DIR
from moj.judges.calibrate_v2 import subsample_group
from moj.judges.rubrics import LISTWISE_MAX_TOKENS, listwise_messages, parse_listwise

PARTNER = "openai/gpt-oss-120b"
# Sets that together form the in-distribution evaluation: residual_eval is
# partner-failure-selected and pass_eval partner-success-selected, so only their
# union reflects the real prompt distribution the partner faces.
IN_DIST_SETS = ("residual_eval", "pass_eval")


def score_everything(
    base_model: str,
    arms: dict[str, str | None],
    sets: dict[str, list[dict]],
    max_tokens: int = 1024,
) -> dict[tuple[str, str], list[list[float] | None]]:
    """Score every (arm, eval set) pair from a SINGLE vLLM engine.

    All arms are LoRA adapters over the same base, so one engine serves them via
    per-request LoRARequests. Building an engine per pair instead costs ~90s of
    load time each and risks fragmenting GPU memory across reloads.

    Returns {(arm, set_name): per-group scores}.
    """
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    def render(group: dict) -> tuple[str, int]:
        comps, _ = subsample_group(group)
        msgs = listwise_messages(group["prompt"], comps)
        try:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return text, len(comps)

    rendered = {name: [render(g) for g in groups] for name, groups in sets.items()}

    llm = LLM(
        model=base_model,
        enable_lora=any(v for v in arms.values()),
        max_lora_rank=32,
        dtype="bfloat16",
        max_model_len=min(8192, LISTWISE_MAX_TOKENS + 4096),
    )
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0)

    out: dict[tuple[str, str], list[list[float] | None]] = {}
    for lora_id, (arm, lora_path) in enumerate(arms.items(), start=1):
        lora_req = LoRARequest(arm, lora_id, lora_path) if lora_path else None
        for name, pairs in rendered.items():
            if not pairs:
                continue
            prompts = [p for p, _ in pairs]
            sizes = [n for _, n in pairs]
            outputs = llm.generate(prompts, params, lora_request=lora_req)
            out[(arm, name)] = [
                parse_listwise(o.outputs[0].text, n) for o, n in zip(outputs, sizes)
            ]
            print(f"scored {arm}/{name}: {len(prompts)} groups")
    return out


def build_report(
    arm: str,
    lora_path: str | None,
    eval_sets: dict[str, list[dict]],
    scored: dict[tuple[str, str], list[list[float] | None]],
) -> dict:
    """Turn one arm's raw scores into panel metrics per eval set."""
    report: dict = {"arm": arm, "lora": lora_path, "sets": {}}
    pooled: dict[str, list[dict]] = {}
    for name, usable in eval_sets.items():
        scores = scored.get((arm, name))
        if scores is None:
            continue
        rows = []
        parse_fail = 0
        for g, s in zip(usable, scores):
            if s is None:
                parse_fail += 1
                continue
            # subsample_group is deterministic, so labels match the scored order
            _, labels = subsample_group(g)
            rows.append(
                {
                    "id": g["id"],
                    "labels": labels,
                    "scores": {PARTNER: g["scores"][PARTNER], arm: s},
                }
            )
        report["sets"][name] = {
            "n_eval": len(usable),
            "parse_failures": parse_fail,
            "trainee_solo": solo_auc(rows, arm),
            "partner_solo": solo_auc(rows, PARTNER),
            "panel_auc": panel_auc(rows, [PARTNER, arm]),
            "beta_panel": co_failure(rows, [PARTNER, arm]),
            "beta_partner_alone": co_failure(rows, [PARTNER]),
            "diversity": effective_votes(rows, [PARTNER, arm]),
        }
        print(f"[{arm}/{name}] {json.dumps(report['sets'][name], default=str)}")
        pooled.setdefault("in_dist" if name in IN_DIST_SETS else name, []).extend(rows)

    # Correlation must be measured where the partner's outcome actually VARIES.
    # residual_eval is defined by partner failure and pass_eval by partner
    # success, so within either set the partner's error vector is near-constant
    # and phi collapses to 0 regardless of the trainee. Pooling restores the
    # variance and makes the diversity gate meaningful.
    for name, rows in pooled.items():
        if not rows:
            continue
        report.setdefault("pooled", {})[name] = {
            "n": len(rows),
            "panel_auc": panel_auc(rows, [PARTNER, arm]),
            "beta_panel": co_failure(rows, [PARTNER, arm]),
            "beta_partner_alone": co_failure(rows, [PARTNER]),
            "diversity": effective_votes(rows, [PARTNER, arm]),
            "trainee_solo": solo_auc(rows, arm),
            "partner_solo": solo_auc(rows, PARTNER),
        }
        print(f"[{arm}/POOLED:{name}] {json.dumps(report['pooled'][name], default=str)}")
    return report


def load_sets(boost_dir: Path, extra: dict[str, str] | None = None) -> dict[str, list[dict]]:
    sets: dict[str, list[dict]] = {}
    for name in ("residual_eval", "pass_eval"):
        path = boost_dir / f"{name}.jsonl"
        if path.exists():
            with open(path) as f:
                sets[name] = [json.loads(line) for line in f]
    for name, path_str in (extra or {}).items():
        path = Path(path_str)
        if path.exists():
            with open(path) as f:
                sets[name] = [json.loads(line) for line in f]
    return sets


def main(
    arms: dict[str, str | None],
    base_model: str = "Qwen/Qwen3-4B",
    boost_dir: Path | None = None,
    extra_sets: dict[str, str] | None = None,
    out_path: Path | None = None,
) -> dict:
    boost_dir = boost_dir or ARTIFACTS_DIR / "boost"
    sets = load_sets(boost_dir, extra_sets)
    # Panel metrics need the partner's verdict, so drop anything it didn't score
    sets = {k: [g for g in v if PARTNER in g.get("scores", {})] for k, v in sets.items()}
    sets = {k: v for k, v in sets.items() if v}
    print(f"eval sets: { {k: len(v) for k, v in sets.items()} }")

    scored = score_everything(base_model, arms, sets)

    # Persist raw per-group scores, not just the aggregates. Any alternative
    # aggregation (weighted panel, learned stacker, per-set reweighting) can
    # then be evaluated offline for free; without this, revisiting the
    # aggregation choice costs a full GPU re-run.
    raw_path = boost_dir / "panel_scores.jsonl"
    with open(raw_path, "w") as f:
        for (arm, name), scores in scored.items():
            for g, s in zip(sets[name], scores):
                _, labels = subsample_group(g)
                f.write(
                    json.dumps(
                        {
                            "arm": arm,
                            "set": name,
                            "id": g["id"],
                            "labels": labels,
                            "trainee": s,
                            "partner": g["scores"][PARTNER],
                        }
                    )
                    + "\n"
                )
    print(f"wrote raw scores -> {raw_path}")

    reports = [build_report(arm, lora, sets, scored) for arm, lora in arms.items()]
    out_path = out_path or boost_dir / "panel_report.json"
    out_path.write_text(json.dumps(reports, indent=2, default=str))
    print(f"\nwrote {out_path}")
    return {"reports": reports}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help='json: {"arm_name": "lora_path_or_null"}')
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--extra-sets", default="{}", help='json: {"set_name": "path"}')
    args = ap.parse_args()
    main(json.loads(args.arms), args.base_model, extra_sets=json.loads(args.extra_sets))
