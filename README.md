# Routed Judges

Compare individual LLM judges, voting panels and prompt-based routing before
using them as evaluation or reinforcement-learning reward signals.

The repository includes calibration, routing and training tools. Its public,
fully replayable example is a six-judge pairwise comparison using saved
[JudgeAudit](https://github.com/mohamedAtoui/llm-judge-audit) responses.

## Reproduce the public comparison

Python 3.11–3.13 and uv are required. No keys or GPU are needed.

```bash
uv sync --extra dev --locked
uv run python -m moj.analysis.pairwise_panel
uv run pytest -q
```

On the fixed split of 50 calibration and 100 evaluation comparisons:

| Method | Correct / evaluation cases | Fresh model decisions required |
| --- | --- | --- |
| Calibration-selected Qwen3-14B | 74/100 | 100 |
| Six-judge strict majority | 60/100 | 600 |

The panel-minus-individual difference is −14 percentage points, with a paired
bootstrap interval of [−23, −5]. This is retrospective analysis of one small
sample, not a general verdict on ensembling. The panel requires four matching
votes; invalid verdicts abstain and ties fail. Monetary cost was not measured.

[Full report](docs/pairwise-panel.md) · [per-example results](docs/pairwise-panel.json)
· [raw evidence and provenance](evidence/judgebench/manifest.json)

## Try routing

```bash
uv run python scripts/offline_demo.py
```

This separate demo uses explicitly synthetic judges with planted specialisation.
It exercises the real clustering/router pipeline and writes ignored artifacts.
It is a plumbing check, not measured model-performance evidence.

For real experiments, the sequence is dataset → policy completions → judge
calibration → held-out router selection → optional policy training → evaluation.
The router follows [UniRoute](https://arxiv.org/abs/2502.08773); applying it to
judges requires measuring the pool's actual errors and selection uncertainty.

Use `uv run python -m moj.analysis.diagnostics --help` for pool diagnostics. Optional
`embed`, `train` and `modal` extras support larger experiments. Live providers
and GPU jobs require separate credentials and incur charges; no such job runs
in setup, tests or the public replay.

## Structure and limits

- `src/moj/data/`: dataset preparation and ground-truth graders.
- `src/moj/judges/`, `routing/`, `training/`: calibration through policy training.
- `src/moj/analysis/`: diagnostics, comparisons and report generation.
- `tests/`: offline regression checks; `evidence/`: frozen public verdicts.
- `artifacts/` and root `data/`: ignored local experiment outputs.

Code graders execute generated programs and require a disposable sandbox for
untrusted inputs. Historical research notes are preserved in
[docs/results.md](docs/results.md); their complete run artifacts were not included
and those tables were not regenerated here. The public pairwise replay does not
establish downstream reward quality or improved policy training.
