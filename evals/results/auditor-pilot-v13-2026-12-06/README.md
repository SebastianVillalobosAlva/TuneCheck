# Auditor pilot re-run at prompt v13, 2026-12-06

The Dec 1 auditor pilot (PRs #174 and #175) predates auditor prompt v13, merged Dec 5 in
#225 to #229, which refuses a submission that leaves a lost case without a finding. This
re-runs the same pilot on `main` at `9542f6d` (prompt v13): temperature 0 three times, then the
temperature-0.7 sampled set of 10 seeds. Every audit is on Sandbox's two scripted fakes, so
**none of this is an eval result**, and none says whether the findings are right (eval 3's question).

## Index

| Folder | What | Status |
|---|---|---|
| `sampled/turns20/seed1` to `seed10/` | Temperature 0.7, 20 turns, 150k-token cap, 10 audits per seed, 100 in all | **Current** sampled result at v13 |
| `temp0/r1/`, `r2/`, `r3/` | Temperature 0, 20 turns, 150k cap, 10 audits each (5 per fake), three independent repeats | **Current** temperature-0 result at v13 |
| `failed-first-attempt/` | Logs of the first sampled launch, which crashed in the first second of every seed (see below) | Record. No audit ran, nothing to count |
| `scripts/` | `run_pilots.sh` (temp0 loop, as run), `run_sampled.sh`, `sampled_pilot_v13.py` | Record |
| `logs/` | Per-run logs | Record |

Nothing earlier is overwritten. The Dec 1 results stay in `experiments/auditor_pilot_results/`;
their index is updated there to mark these two as current and the Dec 1 v12 run (`fc11a17`) as
superseded for the reason in the next paragraph. Only the `*.audit-run.json` files, each seed's
`summary.json` and `refusals.json` are committed, as before. The full folders (each audit's
base and candidate transcripts for the scripted fakes) are in the gitignored
`runs/auditor-pilot-v13-2026-12-06-full/` and on the agents VM.

## Setup

- Code: `main` at `9542f6d`, auditor prompt v13, `google/gemma-4-E4B-it@4ecc2ba`, bf16, vLLM 0.32.0,
  16,384-token context, on the agents VM, called on its own localhost (no tunnel). No other job of this thread used
  the Gemma server during these runs.
- Temperature 0: `uv run python -m experiments.auditor_pilot --runs 5 --max-steps 20 --max-tokens 150000 --pass-at 8`,
  three times, 20:16 to 20:29 UTC.
- Sampled: temperature 0.7, seed `seed * 100000 + request index`, seeds 1 to 10, as in the Dec 1 sets,
  run as two parallel streams (seeds 1 to 5 and 6 to 10, 20:30 to 20:54 UTC). The Dec 1 patch
  script wrapped an internal function whose return shape changed at v13, so
  `scripts/sampled_pilot_v13.py` changes only that wrapper (diff against
  `experiments/auditor_pilot_results/2026-12-01-sampled/scripts/sampled_pilot.py`). The first launch
  used the old script and failed with `ValueError: too many values to unpack` before any audit; the
  seeds were then re-run in new folders.

## Results

| | v10 `fff1fa3` (Dec 1) | v12 `fc11a17` (Dec 1) | v13 `9542f6d` |
|---|---|---|---|
| Sampled, investigated | 94 of 100 | 96 of 100 | **98 of 100** (95% CI 93.0-99.4) |
| `regressed` | 44 of 50 | 50 of 50 | 49 of 50 |
| `unchanged` | 50 of 50 | 46 of 50 | 49 of 50 |
| Seeds passing 8 of 10 | 10 of 10 | 10 of 10 | 10 of 10 (mean 9.8, sd 0.4, min 9) |
| Refused submissions | 49 | 37 | 47 |
| Temperature 0, investigated | 10 of 10 (one pilot) | not run | **30 of 30** (three pilots) |

- Sampled: the two fallbacks both reached the 20-turn limit (seed 6 `regressed`, seed 8 `unchanged`).
  98 against 96 of 100 is not distinguishable from chance (Fisher two-sided p=0.68), nor 98
  against 94 (p=0.28). The per-fake comparisons were chosen after seeing the results.
- Refusals by reason, 47 in all: 25 for the v13 rule that every lost case needs a finding (the
  new check), 12 metric name not allowed, 8 cited cases did not move as stated, 2 shape errors.
  In every case but the two fallbacks, the audit was investigated in the end.
- Temperature 0: all 30 investigated. Repeats 2 and 3 have identical steps and token counts for
  every audit (median 17 steps; 86,055 tokens median). Repeat 1 differs: one `regressed` audit
  had one refused submission and took 19 steps. So temperature 0 is close to, but not exactly,
  repeatable on the server.
- What it shows: at v13 the auditor still finishes its audits on the fakes, and the new lost-case
  rule did not cost completions. What it does not: the findings' correctness, anything about
  real reports, or sampling beyond 100 audits on two scripted fakes. Audits in one process share
  a seed counter, so the intervals treat them as independent when they are not fully.
- Temperature 0.7 is a stress test. Production runs at temperature 0.

Reproduce the sampled summary from the repo root:

```bash
cd experiments/auditor_pilot_results && python 2026-12-01-sampled/scripts/analyze.py ../../evals/results/auditor-pilot-v13-2026-12-06/sampled/turns20
```
