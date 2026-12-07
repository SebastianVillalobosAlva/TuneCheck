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
headline), eval 1 (scorer agreement) and eval 3 (auditor correctness) are built. None
has a real number yet: that needs more runs on the GPU and human labels. Eval 1's 54
episodes have run and await labels
([run record](results/eval1-run-2026-11-29/summary.json), which holds no score).

```bash
uv run python -m evals.harness                 # the pipeline check on scripted fakes
uv run python -m evals.harness --dataset eval_set          # the code scorer against people
uv run python -m evals.baseline --sheet SHEET --key KEY    # one LLM call against people
uv run python -m evals.harness --dataset scorer_agreement  # eval 1's headline tables
uv run python -m evals.harness --dataset candidates_calibration --k 2 --m 3
uv run python -m evals.harness --dataset candidates_final --k K --m M   # after labels lock
uv run python -m evals.harness --rows evals/results/eval2-pilot-<date>/rows.jsonl --k 2 --m 3  # a pilot; results go beside the rows
```

### The course eval set: `dataset/eval_set.jsonl`

The course template's shape (one row, one `run_one`, one `run_one_baseline`, same
scoring) is eval 1 item by item. Its 54 items are the 27 frozen workflow 1 cases
(`customer_support_v2@2920d22dbeae`) under two prompt variants. Provenance, the rubric,
the composition and what each metric shows on failure are in
[dataset/README.md](dataset/README.md).

- **The system** is the code scorer. `run_one` takes the scorer's six answers on an
  item's episode and says whether they all match the two people's settled answers.
- **The baseline** (`baseline.py`) is one LLM call that reads the same sheet the people
  read and gives the same six answers. Same items, same comparison
  (`eval_set.compare_answers`), same results file shape. It runs against any
  OpenAI-compatible endpoint set in `.env` (`TUNECHECK_BASELINE_BASE_URL`,
  `TUNECHECK_BASELINE_MODEL`, optional `TUNECHECK_BASELINE_API_KEY`). A reply that is not
  six valid answers counts as wrong and is kept; a server failure stops the run and
  writes nothing.
- **Labels.** An item counts only once `dataset/scorer_agreement.jsonl` holds one
  labelled episode for it. Until then both commands print `no rate (n=0)`, say how many
  items await labels, and write no results file.
- **Not the headline.** The single score pools six questions. Each results file also has
  agreement per answer, and eval 1's case-level recall and precision come from
  `--dataset scorer_agreement`.

**Rehearsal.** `uv run python -m evals.rehearse_eval1` runs the whole eval 1 path once on
scripted episodes and FAKE labels (two labelers named `FAKE-a` and `FAKE-b` and a
`FAKE-settled` row), in a temp folder outside the repo: `sheet`, `join`, `score`,
`harness --dataset eval_set`, `harness --dataset scorer_agreement` and `baseline` against a
local stub endpoint. It recounts the confusion tables on its own and feeds `join` the
mistakes people make (one labeler, a name typed two ways, blank answers, a sheet from another
seed). It never writes `dataset/scorer_agreement.jsonl` or `results/`. Its numbers say the
plumbing works and nothing about the scorer. Run it again after any change to `evals/`.

**Still blocked, and on what:**

| Missing | Waits on |
|---|---|
| Labels | Two people reading each episode's sheet (DESIGN, "Schedule", step 2) |
| A hosted-model baseline number | The team's hosted model (decision record 0008) and a key in `.env`. A first number exists from the self-hosted Gemma reader: [results/llm-reader-baseline-2026-12-07](results/llm-reader-baseline-2026-12-07/README.md), 61.1% (33 of 54 items, 95% CI 42.6-77.8 resampling cases) with prompt v2; v1's 46.3% is kept as superseded |
| Eval 2's LLM baseline (reads base and candidate traces per case) | The same model, plus trained candidates; not built yet |
| `judge.py` | Not used: no LLM scores any output. Eval 3 may add a judge later, checked against `findings.jsonl` |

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
- The flag rule is Audit's `compute_flag`, applied through `build_score_summary`. Its
  `FLAG_RULE_VERSION` is recorded in every results file.
- The results file also holds one pooled row agreement. It is labelled "not the
  headline": it counts rows, not candidates, and hides whether detection or false
  alarms failed.

Code: `stats.py` (Wilson interval, range after dropping one source, rate format),
`detection.py` (eval 2), `pipeline_check.py` (the fakes), `harness.py` (the entry
point).
