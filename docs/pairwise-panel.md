# Pairwise panel replay

Replay of saved JudgeAudit verdicts, not a new inference or RL-training experiment.

Selected judge: `qwen14b` on 50 calibration examples; 100 disjoint evaluation examples, seed 42.

| method | correct / all evaluation cases | required fresh decisions |
| --- | --- | --- |
| Selected individual | 74/100 (74.0%) | 100 |
| Six-judge majority | 60/100 (60.0%) | 600 |

Difference: -14.0%; paired bootstrap 95% interval [-23.0%, -5.0%].

Panel coverage: 74/100. Strict majority of all judges; invalids abstain, ties count as failed decisions.

Mean defined pairwise error correlation: 0.154. Undefined constant-vector correlations remain null in the JSON.

Cost: **not measured**. The panel requires 6× as many decision calls. This does not imply the same token, monetary or latency multiplier.

## Limits

- The protocol was added after the historical verdicts existed; this is exploratory retrospective analysis, not a preregistered confirmation.
- Selection uses calibration only. The full evaluation per-judge table is descriptive and must not be used to retune the selection.
- Bootstrap resamples evaluation examples together across all judges, with the selected individual held fixed. It omits selection uncertainty and shared-source dependence.
- Invalid replies count as errors for individual accuracy and as abstentions in voting. Correlations include invalid-decision failures.
- Exact historical model commits and upstream dataset revision were not recorded; frozen data and raw-response hashes are supplied.
- This evaluates pairwise labels, not reward quality after policy training. The routing/training modules require separate experiments.

Source: [JudgeAudit](https://github.com/mohamedAtoui/llm-judge-audit/tree/35bb93d/evidence/six-judges); [JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench), MIT.
