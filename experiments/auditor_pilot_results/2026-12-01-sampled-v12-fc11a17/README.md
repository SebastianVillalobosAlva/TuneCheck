# Auditor pilot, sampled repeats on prompt v12 at `fc11a17` (2026-12-01)

Status: **current** (see [the run index](../README.md)). The 20-turn sampled set on the newest
head of #175. That commit landed after the
[`13e8b0b` run](../2026-12-01-sampled-v12/README.md) and changed what a refusal says: it names
the finding by id, says a metric or signal can be left out, and points to the other field when
the name belongs there. Both commits call themselves prompt v12, so a saved report cannot tell
them apart. Use the commit.

## Setup

- Code: #175 at `fc11a17`, unchanged. This commit includes `main` as of `f816ea9`, with the
  shared model client (decision 0011).
- Everything else as in the earlier sampled sets: the runtime patch
  `../2026-12-01-sampled/scripts/sampled_pilot.py` (temperature 0.7, seed
  `seed * 100000 + request index`, refusals logged), `google/gemma-4-E4B-it@4ecc2ba`, bf16,
  vLLM 0.32.0, 16,384-token context, SSH tunnel, seeds 1 to 10 (1 to 4 together, then 5 to
  10), `run_pilot(runs=5, max_steps=20, max_tokens=150000, pass_at=8)`. 06:29 to 06:41 UTC.
- The first request of an audit, before the sampling patch, is byte-identical to the one on
  `fff1fa3` (baseline), for both fakes. Later turns were not compared.

## Results

| | v10 `fff1fa3` | v12 `13e8b0b` | v12 `fc11a17` |
|---|---|---|---|
| Investigated | 94 of 100 | 97 of 100 | 96 of 100 (95% CI 90.2-98.4) |
| `regressed` investigated | 44 of 50 | 48 of 50 | 50 of 50 |
| `unchanged` investigated | 50 of 50 | 49 of 50 | 46 of 50 |
| Per seed, of 10 | mean 9.4, min 8 | mean 9.7, min 9 | mean 9.6, sd 0.49, min 9 |
| Seeds passing 8 of 10 | 10 of 10 | 10 of 10 | 10 of 10 |
| Fallbacks after the same metric refusal 4 times in a row | 5 | 0 | 0 |
| Audits with a metric-name refusal | 10 | 15 | 19 |
| Of those, investigated in the end | 4 of 10 | 13 of 15 | 15 of 19 |
| Longest run of metric-name refusals in one audit | 4 | 2 | 1 |

Per seed, investigated of 10:

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| `fc11a17` | 10 | 9 | 10 | 10 | 9 | 9 | 10 | 10 | 10 | 9 |

Refused submissions by reason:

| Reason | v10 `fff1fa3` | v12 `13e8b0b` | v12 `fc11a17` |
|---|---|---|---|
| Metric name not allowed | 25 | 16 | 19 |
| Cited cases did not move as stated, or lack the named signal | 17 | 13 | 17 |
| Empty `case_ids` | 4 | 3 | 1 |
| Shape error (missing or extra field, wrong type) | 3 | 3 | 0 |
| All | 49 | 35 | 37 |

The rejected metric names were `task_success` and `protected_field_changes`. Neither is a
signal name, so the new "put it in the other field" hint never appeared in this run.

Turn on which the submission was accepted (investigated audits only): `regressed` turn 17 in
25 of 50, 6 to 16 in 14, 18 to 19 in 11. `unchanged` turn 17 in 28 of 46, 3 to 16 in 15, 18
to 20 in 3.

Tokens per audit (median, max): `regressed` 103,175 and 129,585, `unchanged` 66,366 and
120,961. 50 distinct (turns, tokens, refusals) triples among 50 `regressed` audits, 27 among
50 `unchanged`.

## The 4 fallbacks, one pattern

All four are `unchanged` audits that reached the 20-turn limit (seed2 `unchanged-4`, seed5
`unchanged-4`, seed6 `unchanged-2`, seed10 `unchanged-5`).

1. Turn 17: refused because every rejected finding (6 or 14 of them) used the metric
   `task_success`.
2. Turns 18 to 20: refused because finding `f1` says `improvement` on case `cs-001`, which
   did not move that way. The model switched between naming `task_success_rate` and naming no
   metric, and kept the finding.

So the metric name was fixed on the next turn and the audit then failed on the claim itself.
Refusals of this kind also appear in the v10 baseline, where all 8 `unchanged` audits with a
refusal still finished. Here 3 of 7 did.

## What this shows and what it does not

- The failure #175 targets did not recur: no audit got two metric-name refusals in a row, and
  all 50 `regressed` audits finished (44 of 50 in the baseline, Fisher two-sided p=0.027).
- `unchanged` finished 46 of 50 against 50 of 50 (p=0.12). That could be chance, but all four
  failures share the pattern above. A refusal that says to drop the finding when no cited case
  moved is one thing to try; that is Audit's call.
- The overall rate, 96 against 94 of 100 (p=0.75), and against 97 on `13e8b0b`, is **not**
  distinguishable from chance.
- The per-fake and per-reason comparisons were chosen after seeing the results and are not
  corrected for being several.
- 100 audits on two scripted fakes. Audits in one process share a seed counter, so they are
  not fully independent. The intervals and p values treat them as independent.
- Temperature 0.7 is a stress test. Production runs at temperature 0.

Reproduce from this folder's parent:

```bash
python 2026-12-01-sampled/scripts/analyze.py 2026-12-01-sampled-v12-fc11a17/turns20
```

```bash
python 2026-12-01-sampled-v12/scripts/compare.py 2026-12-01-sampled/turns20 2026-12-01-sampled-v12-fc11a17/turns20
```
