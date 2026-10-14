# Evaluation

**Evaluations carry more weight than any other part of the build.** Any claim that your
system works needs numbers behind it. Hand us the eval set, the harness that runs it,
the scores, and what you changed after reading them.

We would rather read a project that measured an honest failure than one that claims
success with no numbers behind it.

Read this before you write much code, because two of the five requirements below are
expensive to retrofit.

## The five things that make an evaluation credible

### 1. A baseline

Something simpler than your system, run on the same test set. BM25, a keyword filter,
one prompt and no agents.

Without a baseline, 73 percent means nothing, and it may be worse than grep.

Put yours in [evals/baseline.py](evals/baseline.py). Keep it simple, and run it. A
baseline you assert in the paper without running is not a baseline.

### 2. Ground truth, and who made it

Say how you produced the labels and how many you produced. Hand-labeling 200 examples
is real work, so budget for it in week one rather than discovering it in week seven.

Document it in [evals/dataset/README.md](evals/dataset/README.md):

- Where the inputs came from
- Who wrote the labels, and when
- The instructions the labellers followed
- How you handled disagreement between labellers
- How many examples, and how they split across the cases you care about

If an LLM produced your labels, say so and check a sample by hand. Until someone has
read them, you do not know what they say.

### 3. Metrics that measure what you claim

Check this before you commit to a metric. Cosine similarity between a document and its
summary rewards copying the document, so it tells you nothing about faithfulness.

**If you cannot say what the metric shows when your system fails, pick a different
metric.** Write that sentence down for each metric in `evals/dataset/README.md`.

### 4. Sample size

Report n beside every rate, with a confidence interval. Twenty questions cannot
separate 80 percent from 60 percent.

The harness in [evals/harness.py](evals/harness.py) computes a Wilson interval for you.
Use it, and put the interval in the paper next to the number.

### 5. A judge you checked

If an LLM scores your output, score a sample yourself and report how often you and the
judge agree. Until you check it, you do not know what its scores mean.

[evals/judge.py](evals/judge.py) has the agreement check. Score at least 30 examples by
hand, run the comparison, and report the agreement rate in the paper. An agreement rate
below about 0.8 means your judge is measuring something other than what you think.

## Running the evals

```bash
# the baseline, on the same set
uv run python -m evals.baseline

# your system
uv run python -m evals.harness

# judge agreement against your hand-scored sample
uv run python -m evals.judge --check-agreement
```

Results land in `evals/results/` as timestamped JSON. Commit them. Your score history over the
semester is evidence of the work, and it gives you the "what we changed after reading
the numbers" section.

## What to report

For every claim in the paper and the slides:

| Report | Not |
|---|---|
| "68.5% (n=200, 95% CI 61.8-74.5), baseline 41.0%" | "68.5%" |
| "judge agreement 0.84 on 30 hand-scored examples" | "we used an LLM judge" |
| "p50 2.1s, p95 6.8s at 4 concurrent" | "it is fast" |
| "$0.019 per report, 1,100 input and 400 output tokens" | "cheap" |

## The failure mode we see most

Teams build for seven weeks, then evaluate in the last one. The evaluation comes out
thin, no baseline exists to compare against, and measuring changes nothing because no
time remains to act on it.

Build the eval set before the system instead. Twenty examples with real labels in week
one, grown to a few hundred by check-in 1, give you something to steer by all semester.
They also make the paper easier to write, because you will have the numbers and the
story of how they moved.

## Benchmarks are separate

`evals/` answers "is the output any good?". [benchmarks/](benchmarks/) answers "how fast
and how expensive?". Both are required. See
[benchmarks/README.md](benchmarks/README.md).
