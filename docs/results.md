# Historical routing experiment notes

These notes were recovered from the original local working copy. The complete
calibration and training artifacts behind these tables are not included in this
publication, so these numbers were not regenerated during the cleanup. Treat them
as historical author notes, not independently verified or generally applicable
claims. The [pairwise panel replay](pairwise-panel.md) has checked-in raw evidence
and an offline reproduction command.

## The question

If you use LLM judges as the reward signal for RL, can you route each prompt to
whichever judge is best for it — the way UniRoute (arXiv 2502.08773) routes
*answering* models — and beat both a single fixed judge and an expensive
ensemble?

Answer: no, in two independent setups, for one root cause. But the experiment
produced a practical result worth more than the original hypothesis.

## Two pools, two experiments

**v1** — 7 frontier generalists (GPT-5.4, Claude Sonnet 4.6, Gemini 2.5 Flash,
DeepSeek v3.2, Qwen3-235B, Llama-3.3-70B, Kimi K2.6), 585 prompts, judges scored
by binary agreement with ground truth.

**v2** — 7 open-weight judges chosen to *decorrelate* rather than to maximise
strength: a cheap tier, a code specialist, an OpenAI-open model, a small Google
model, two newest-generation open models, and one rubric variant (same weights,
adversarial-verifier instructions). Scored on 644 mined discriminative groups
(every group has both correct and incorrect completions) by within-group AUC —
the quantity GRPO actually consumes — plus 300 human-labelled HelpSteer2 chat pairs.

## Result 1: routing has no headroom, in either pool

| | v1 (frontier) | v2 (decorrelated open) |
|---|---|---|
| mean pairwise error correlation φ | +0.58 | +0.44 |
| Kish effective votes (of 7) | 1.57 (22% independent) | 1.93 (28%) |
| split-half stability of best-judge-per-domain | 37% | 62% |
| routing headroom over best single judge | +0.010, CI [−0.001, +0.039] | **+0.000, CI [−0.000, +0.009]** |

Deliberate diversity engineering *worked* — correlation dropped, effective votes
and stability rose — and routing still bought nothing, because one judge
dominates every domain. The v2 headroom estimate is an optimistic bound (the
oracle picks the per-domain winner using the same data it is scored on) and it
is still zero.

v1's 22% independence ratio independently reproduces "Nine Judges, Two Effective
Votes" (arXiv 2605.29800), which reports 2.2/9 = 24% on a different task
distribution.

## Result 2: changing the rubric decorrelates *less* than changing the model

| pair | φ |
|---|---|
| qwen3-235b vs **same model, strict adversarial rubric** | **+0.78** (highest in pool) |
| qwen3-235b vs any *different* model (mean) | +0.46 |

Asking the same weights to judge differently produced the most correlated pair
in the entire pool. Judge errors live in the weights, not the prompt — so prompt
diversity is not a cheap substitute for model diversity.

## Result 3: difficulty-aware cascading also fails, for the same reason

Route cheaply by default, escalate to the strong judge when the cheap one looks
likely to be wrong (pre-hoc: logistic model on prompt embeddings; post-hoc: the
cheap judge's score dispersion; hybrid: both). Nested 5-fold CV, prompt-level
splits, thresholds fit on train folds only:

| policy | AUC | $/1k groups |
|---|---|---|
| cheap only (gpt-oss-120b) | 0.9206 | 0.23 |
| **cascade (hybrid, CV)** | **0.9210** | 0.41 |
| strong only (qwen3.6-35b) | 0.9341 | 3.94 |

The cascade recovers +0.04 points for 1.8x the cheap cost. It escalates only 5%
of groups because the difficulty signals cannot find the groups where the cheap
judge is wrong *and* the strong judge is right — those two judges correlate at
φ=0.59. Where the cheap judge fails, the expensive one usually fails too.

That is the unifying explanation for all three negative results: **routing can
only pay when judges fail on different items, and frontier-adjacent judges do
not.**

## Result 4: judge *selection* dominates judge *routing*

| judge | AUC | chat acc | $/1k groups | AUC per $ |
|---|---|---|---|---|
| qwen/qwen3.6-35b-a3b | 0.934 | 0.849 | 3.94 | 0.24 |
| **openai/gpt-oss-120b** | **0.921** | 0.801 | **0.23** | **4.00** |
| deepseek/deepseek-v4-flash | 0.886 | 0.827 | 0.31 | 2.86 |
| qwen/qwen3-235b-a22b-2507 | 0.848 | 0.749 | 0.11 | 7.71 |
| qwen3-235b + strict rubric | 0.846 | 0.746 | 0.11 | 7.69 |
| qwen/qwen3-coder | 0.815 | 0.707 | 0.78 | 1.04 |
| google/gemma-3-27b-it | 0.783 | 0.763 | 0.31 | 2.52 |

The spread between judges (15 points) is an order of magnitude larger than
anything routing could recover (0–1 points), and it is available for free by
picking one model. `gpt-oss-120b` lands within 1.3 points of the best judge at
1/17th its cost, and beats every frontier proprietary judge measured in v1 —
some of which cost over 100x more per call.

Also note the code specialist was the *second-worst* judge on code (0.815).
Specialisation in generation did not transfer to judging.

## Result 5 (null, and the positive control says why): the RL arms are uninformative

Three GRPO runs on Qwen3-1.7B + LoRA, identical prompts (500), hyperparameters and
seed, differing only in reward source. Scored on 220 verifiable test prompts with
ground truth, compared pairwise with McNemar:

| arm | accuracy | vs base: prompts changed | verdict |
|---|---|---|---|
| base (untrained) | 0.659 | — | — |
| **verifiable (ground truth)** | 0.645 | 11 of 220 | indistinguishable |
| cheap judge (gpt-oss-120b) | 0.664 | 11 of 220 | indistinguishable |
| best judge (qwen3.6-35b) | 0.650 | 6 of 220 | indistinguishable |

**Do not read this as "all reward signals are equivalent."** The `verifiable` arm is a
positive control: it trains against perfect, noise-free ground truth, so if any reward
signal could move this policy at this training scale, that one would. It changed the
model's answer on 11 of 220 prompts and did not beat the untrained baseline.

The correct conclusion is that **500 prompts x 1 epoch of LoRA GRPO does not move
Qwen3-1.7B measurably**, so the experiment cannot discriminate between reward *sources*
regardless of the statistics applied to it. The paired comparison could have resolved a
~3 point difference (paired MDE 0.022-0.038); the arms did not differ by even that much
from *not training at all*.

Reporting this as "the cheap judge matches the expensive judge in RL" would be
unsupported — the design lacks a working manipulation, and the positive control is what
reveals it. A real test needs roughly 10-20x the training budget (more prompts, more
epochs, and ideally a base model with more headroom than 0.73 math accuracy). The offline
results above do not depend on this arm and stand on their own.

Judge spend for the arms: $0.10 (gpt-oss) and $1.88 (qwen3.6) for 496 calls each — a 19x
ratio that matches the calibration cost measurements.

## Practical guidance this supports

1. **Measure your pool before building a router.** `moj.analysis.diagnostics`
   reports φ, Kish effective votes, and split-half stability of the best judge
   per domain. If effective votes / k < 0.5, or stability < 70%, routing and
   ensembling will not help — ours were 0.28 and 62%.
2. **Spend the search budget on picking one judge, not on orchestrating several.**
3. **Do not buy rubric diversity expecting decorrelation.**
4. **Ensembling can be actively harmful**: v1's 7-judge majority vote (0.783)
   scored *below* its best single judge (0.823).

## Result 6: judge diversity CAN be manufactured — but it costs more accuracy than it buys

The findings above say orchestration fails because judges err together. The
[Co-Failure Ceiling](https://arxiv.org/html/2606.27288) proves no router, vote or cascade
can beat 1−β (β = rate all judges fail together) and treats β as a fixed property of the
pool. [Nine Judges](https://arxiv.org/pdf/2605.29800) closes by asking for models that
"genuinely differ" without offering a method. We tested whether β is *trainable*.

**Method.** Take the partner judge P (gpt-oss-120b). Mine 4,270 discriminative groups from
NuminaMath (8 completions each, every one verified by answer-matching — no LLM labels).
P fails 34.5% of them; that failure set is the *residual*. LoRA-SFT a Qwen3-4B trainee on
the residual (+10% replay), and — as the control that isolates targeting from generic
fine-tuning — an identical trainee on a **size-matched uniform sample** (3,081 examples
each, same epochs/LR/seed). Evaluate both plus the untrained base on 1,760 prompt-disjoint
held-out groups.

| arm | φ(trainee,P) | effective votes | trainee AUC | panel AUC | β |
|---|---|---|---|---|---|
| partner alone | — | 1.00 | — | 0.774 | 0.250 |
| + untrained base | +0.338 | 1.49 | 0.679 | 0.766 | 0.176 |
| + uniform-trained (control) | +0.164 | 1.72 | 0.610 | 0.673 | 0.148 |
| + **residual-trained** | **+0.011** | **1.98 / 2.00** | 0.510 | 0.633 | **0.140** |

**What worked.** Error correlation is trainable, and the dose-response is monotone: the
more sharply the trainee is targeted at the partner's failures, the more decorrelated it
becomes (φ 0.338 → 0.164 → 0.011; effective votes 1.49 → 1.72 → **1.98 of a possible
2.00, i.e. 99% independence**). On the hard groups specifically, **β fell from 0.702 to
0.558 with disjoint 95% CIs** ([0.657,0.745] vs [0.510,0.605]) — 64 more of 440 partner
failures rescued than the untrained baseline. The ceiling moved.

**What failed, and why it matters more.** The diversity was bought with accuracy. The
residual-trained judge collapses on easy items (AUC 0.744 → 0.507 on partner-pass groups),
so the equal-weight panel *drops* from 0.766 to 0.633 — below the partner alone (0.774).
Pooled β does fall monotonically (0.176 → 0.148 → 0.140) but the residual arm's CI overlaps
the uniform control's, so the pre-registered primary gate **fails**: residual-targeting is
not distinguishable from generic fine-tuning at the pooled level.

**Reading.** This is the classical accuracy–diversity trade-off of ensemble learning
(Krogh & Vedelsby's ambiguity decomposition), demonstrated for LLM judges with a controlled
A/B. Manufacturing diversity is possible — we drove a judge pair to near-perfect
independence, on this evaluation — but a decorrelated-yet-weak judge is not worth
averaging in. The open question is no longer "can correlation be reduced?" (yes) but "can
it be reduced while preserving accuracy?" Concrete next steps this points to: much larger
replay fractions, lower LR / fewer epochs (the collapse looks like over-fitting to hard
cases), a stronger trainee, and confidence-weighted rather than equal-weight aggregation.

Pre-registered gate outcomes: PRIMARY fail, QUALITY fail, SECONDARY (decorrelation) **pass**.

## Limitations

- **The RL arms are a null with a failed manipulation** (Result 5). The offline
  claims do not rest on them, but the practical claim "you can train with the
  cheap judge" is supported only by the offline AUC/BoN correspondence, not
  demonstrated end to end.
- **One policy model, one prompt distribution.** Everything is Qwen3-1.7B on
  GSM8K/MATH/MBPP/HelpSteer2. Judge rankings may differ elsewhere.
- **Chat is measured against human helpfulness ratings** (HelpSteer2, margin >= 2),
  which is a cleaner label than v1's LLM-derived preferences but still a single
  annotation scheme.
- **The v1 discriminative subset was small** (46 rows). It motivated v2's design;
  the v2 numbers (644 groups) are the ones to cite.
- **Costs are list prices x measured tokens** at a point in time, and model
  pricing moves quickly. The ratios are historical measurements too; neither absolute prices nor ratios are guaranteed to persist.

## Cost of producing these results

$19 of API spend and roughly $24 of GPU credit, end to end, including the
false starts. The methodological reason it stayed this cheap:

- a **$0.03 format preflight** caught three judges that would have corrupted a
  paid run (one silently returning nothing, one dropping a score, one truncating);
- the **go/no-go gate** killed the original hypothesis for $10 rather than after a
  week of RL training;
- **judging 4 completions instead of 8**, after measuring that a reasoning judge
  spends 14k output tokens on 8 and 6-7.6k on 4, cut the calibration run from a
  projected $19 to $4.51;
- every judgment is **disk-cached** by (model, messages, params), so re-runs and
  resumed jobs never re-bill.
