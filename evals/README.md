# Evals

`evals/` answers "is the output any good?". [benchmarks/](../benchmarks/) answers "how
fast and how expensive?". Both are required.

Read [EVALUATION.md](../EVALUATION.md) for the bar you are being held to. This file is
just the mechanics.

## Layout

| Path | What it is |
|---|---|
| `dataset/eval_set.jsonl` | Your eval set. One JSON object per line |
| `dataset/human_scores.jsonl` | Your hand-scored sample, for the judge agreement check |
| `dataset/README.md` | **Provenance.** Who made the labels, how many, and how |
| `harness.py` | Runs the eval set against your system. Computes the interval |
| `baseline.py` | Runs the simpler approach against the same set |
| `judge.py` | The LLM judge, and the agreement check that validates it |
| `results/` | Timestamped JSON, one file per run. Commit these |

## What you implement

Three functions. Everything else works as given.

| Function | File | Does |
|---|---|---|
| `load_dataset` | `harness.py` | Reads your eval set. Add whatever fields you need |
| `run_one` | `harness.py` | Calls your system on one example, returns (output, correct) |
| `run_one_baseline` | `baseline.py` | Same, for the simple approach |
| `judge_one` | `judge.py` | Only if an LLM scores your output |

`run_one` and `run_one_baseline` must use the same scorer. Same set, same scoring,
different system. Otherwise the comparison says nothing.

## Running

```bash
uv run python -m evals.harness --limit 20   # fast loop while developing
uv run python -m evals.harness              # the whole set
uv run python -m evals.baseline             # the comparison
uv run python -m evals.judge --check-agreement
```

## Commit your results

`results/` is version controlled on purpose. Your score history is evidence of the work,
and it gives you the "what we changed after reading the numbers" section of the paper. A project with one results file dated the day before the deadline
tells us when you started evaluating.
