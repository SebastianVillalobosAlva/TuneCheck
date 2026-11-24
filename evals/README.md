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

## TuneCheck's evals: what runs now

The design is in [DESIGN.md](DESIGN.md). Eval 2 (detection and false alarms, the
headline), eval 1 (scorer agreement) and eval 3 (auditor correctness) are built. None has a real number yet: that needs runs on the GPU and human labels.

```bash
uv run python -m evals.harness                 # the pipeline check on scripted fakes
uv run python -m evals.harness --dataset candidates_calibration --k 2 --m 3
uv run python -m evals.harness --dataset candidates_final --k K --m M   # after labels lock
uv run python -m evals.baseline                # says what the baseline will do, then stops
```

- **The pipeline check** (the default run) builds comparisons from the scripted
  fakes, labels them from the fake's own count of lost cases, and runs eval 2
  end to end at k=2 and m=3. It proves the plumbing. It is **not a result**: the
  fakes fail exactly the cases they were written to fail, and no person read a
  trace. Its file goes to `results/pipeline/`, out of the score history, and says
  so at the top.
- **Candidate datasets** (`dataset/candidates_*.jsonl`) need `--k` and `--m`.
  There is no default for a number that gets reported. The default run never
  reads `candidates_final.jsonl`. A missing file means the labels are not locked
  yet.
- Until there are real candidates with verification labels, **no real number
  exists**. Every rate prints with its n and a 95% interval, and a rate with
  n=0 prints `no rate (n=0)`.
- The flag rule is `evals.detection (interim; Audit's FLAG_RULE_VERSION does not
  exist yet)`. It is recorded in every results file and is replaced when Audit's
  rule lands.
- The results file also holds one pooled row agreement. It is labelled "not the
  headline": it counts rows, not candidates, and hides whether detection or false
  alarms failed.

Code: `stats.py` (Wilson interval, range after dropping one source, rate format),
`detection.py` (eval 2), `pipeline_check.py` (the fakes), `harness.py` (the entry
point).
