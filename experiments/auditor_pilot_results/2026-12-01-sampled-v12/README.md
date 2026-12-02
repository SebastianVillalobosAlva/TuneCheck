# Auditor pilot, sampled repeats on prompt v12 (2026-12-01)

Status: **superseded** by [the `fc11a17` run](../2026-12-01-sampled-v12-fc11a17/README.md)
(see [the run index](../README.md)): that commit changed the refusal text after this run, under
the same prompt version. A rerun of the 20-turn sampled set in
[`../2026-12-01-sampled/`](../2026-12-01-sampled/README.md) on #175 at `13e8b0b`, which quotes
the rejected metric name back to the model when a submission is refused.

## Setup

- Code: #175 at `13e8b0b` (prompt v12), unchanged. The same runtime patch as the baseline,
  `../2026-12-01-sampled/scripts/sampled_pilot.py`: temperature 0.7, seed
  `seed * 100000 + request index`, and every refused `submit_findings` logged
  (`refusals.json`).
- Model: `google/gemma-4-E4B-it@4ecc2ba`, bf16, vLLM 0.32.0 on the agents VM, 16,384-token
  context, reached over an SSH tunnel.
- Seeds 1 to 10, `run_pilot(runs=5, max_steps=20, max_tokens=150000, pass_at=8)`: 100 audits.
  Seeds 1 to 4 ran together, then 5 to 10, as in the baseline. 06:10 to 06:23 UTC.
- The branch merged `main` two minutes after the run started (`f816ea9`), which brings in the
  shared model client (decision 0011) among other changes. The pilot was **not** rerun on
  that commit.
- The first request of an audit, before the sampling patch, is byte-identical for both fakes
  on `fff1fa3` (baseline), `13e8b0b` and `f816ea9` (sha256 of the saved bodies
  `9a236641f467...`, from `scripts/first_request.py`). Later turns were not compared.
- Kept: each seed's `summary.json`, `refusals.json` and each audit's `audit-run.json`.

## Results against the baseline

| | v10 (baseline) | v12 (this run) |
|---|---|---|
| Investigated | 94 of 100 (95% CI 87.5-97.2) | 97 of 100 (95% CI 91.5-99.0) |
| `regressed`, `unchanged` investigated | 44 of 50, 50 of 50 | 48 of 50, 49 of 50 |
| Per seed, of 10 | mean 9.4, sd 0.66, min 8 | mean 9.7, sd 0.46, min 9 |
| Seeds passing 8 of 10 | 10 of 10 | 10 of 10 |
| Fallbacks | 6 | 3 |
| Fallbacks after the same metric refusal 4 times in a row | 5 | 0 |
| Audits with a metric-name refusal | 10 | 15 |
| Of those, investigated in the end | 4 of 10 | 13 of 15 |
| Longest run of metric-name refusals in one audit | 4 | 2 |

Per seed, investigated of 10:

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| v10 | 10 | 10 | 9 | 10 | 9 | 9 | 8 | 10 | 10 | 9 |
| v12 | 10 | 10 | 10 | 9 | 10 | 10 | 9 | 9 | 10 | 10 |

Refused submissions by reason:

| Reason | v10 | v12 |
|---|---|---|
| Metric name not allowed | 25 | 16 |
| Cited cases did not move as stated, or lack the named signal | 17 | 13 |
| Empty `case_ids` | 4 | 3 |
| Shape error (missing or extra field, wrong type) | 3 | 3 |
| All | 49 | 35 |

Turn on which the submission was accepted (investigated audits only): `regressed` turn 17 in
26 of 48, 6 to 16 in 15, 18 to 19 in 7. `unchanged` turn 17 in 24 of 49, 3 to 13 in 14, 18 to
20 in 11.

Tokens per audit (median, max): `regressed` 101,786 and 141,581 (v10: 104,018 and 148,771),
`unchanged` 66,353 and 120,869 (v10: 66,341 and 130,027). 50 distinct (turns, tokens,
refusals) triples among 50 `regressed` audits, 26 among 50 `unchanged`.

## The 3 fallbacks

All reached the 20-turn limit.

| Audit | Refusals (turn: reason) |
|---|---|
| seed4 `regressed-3` | 17: cases lack `new_forbidden_actions`. 19: shape error. 20: same as 17 |
| seed7 `regressed-4` | 17: metric `protected_field_changes` (not repeated). 18: cases did not move. 19: shape error. 20: same as 18 |
| seed8 `unchanged-3` | 20: metric `tool_calls`, on the last turn |

## What this shows and what it does not

- The failure #175 targets did not recur: no audit sent a bad metric name more than twice in
  a row, and 5 baseline fallbacks of that kind became 0 (Fisher two-sided p=0.059).
- After a metric-name refusal, 13 of 15 audits finished, against 4 of 10 (p=0.028). This
  comparison was chosen after seeing the results, and it is one of three.
- The overall rate, 97 against 94 of 100, is **not** distinguishable from chance (p=0.50).
- The change does not stop the first wrong name: 15 audits had one, against 10.
- Two of the three fallbacks got the same "cases did not move" or "lack the signal" refusal
  twice, so a wrong case citation is the next cause to look at.
- 100 audits on two scripted fakes. Audits in one process share a seed counter, so they are
  not fully independent. The intervals and p values treat them as independent.

Reproduce the tables from this folder's parent:

```bash
python 2026-12-01-sampled/scripts/analyze.py 2026-12-01-sampled-v12/turns20
```

```bash
python 2026-12-01-sampled-v12/scripts/compare.py 2026-12-01-sampled/turns20 2026-12-01-sampled-v12/turns20
```
