# Auditor pilot, sampled repeats (2026-12-01)

Status (see [the run index](../README.md)): the 20-turn set is the baseline for the prompt
v12 reruns and is superseded by the newest of them once #175 merges. The temperature-0 run is superseded. The
24-turn setting was not adopted. No result here was changed or removed.

Decision 0009 pilot for #162 (auditor prompt v10), repeated 20 times with sampling on so
repeats differ. The pilot on its own runs at temperature 0, where vLLM repeats were close to
identical (`temp0-baseline/`, 10 of 10 investigated).

## Setup

- Code: #162 at `fff1fa3`, unchanged. `scripts/sampled_pilot.py` patches two things at runtime
  only: each request gets temperature 0.7 and its own seed (`seed * 100000 + request index`),
  and each refused `submit_findings` is logged with its turn and error text (`refusals.json`).
- Model: `google/gemma-4-E4B-it@4ecc2ba`, bf16, vLLM on the agents VM, 16,384-token context,
  reached over an SSH tunnel.
- Per seed: `run_pilot(runs=5, max_tokens=150000, pass_at=8)` on the `regressed` and
  `unchanged` fakes, so 10 audits per seed and 100 audits per set.
- Two sets, same 10 seeds: `turns20/` (max_steps 20, the #155 setting) and `turns24/`
  (max_steps 24). The submit window is 4 turns in both (a quarter of max_steps, at most 4).
- Kept: each seed's `summary.json`, `refusals.json`, and each audit's `audit-run.json`.
  The fake comparisons and reports are left out (about 30 MB per set). Re-create the tables
  with `python scripts/analyze.py turns20` (or `turns24`).

## Results

| Set | Investigated | Per seed (of 10) | Seeds passing 8 of 10 | `regressed` fallbacks | `unchanged` fallbacks |
|---|---|---|---|---|---|
| Temperature 0, 20 turns (one run) | 10 of 10 | 10 | 1 of 1 | 0 | 0 |
| 0.7, 20 turns | 94 of 100 (95% CI 87.5-97.2) | mean 9.4, sd 0.66, min 8 | 10 of 10 | 6 of 50 | 0 of 50 |
| 0.7, 24 turns | 84 of 100 (95% CI 75.6-89.9) | mean 8.4, sd 0.92, min 7 | 9 of 10 | 12 of 50 | 4 of 50 |

Per seed, investigated of 10:

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 turns | 10 | 10 | 9 | 10 | 9 | 9 | 8 | 10 | 10 | 9 |
| 24 turns | 7 | 10 | 8 | 9 | 10 | 8 | 8 | 8 | 8 | 8 |

Turn on which the submission was accepted (investigated audits only):

| Set | `regressed` | `unchanged` |
|---|---|---|
| 20 turns | 17 in 25 of 44; 6 to 16 in 15; 18 to 20 in 4 | 17 in 23 of 50; 4 to 10 in 17; 14 to 20 in 10 |
| 24 turns | 20 to 21 in 19 of 38; 6 to 16 in 19 | 21 to 24 in 35 of 46; 4 to 13 in 11 |

Tokens per audit (median, max): 20 turns `regressed` 104,018 and 148,771, `unchanged` 66,341
and 130,027. 24 turns `regressed` 139,840 and 151,515, `unchanged` 101,443 and 149,696.

Repeats now differ: 50 distinct (turns, tokens, refusals) triples among 50 `regressed`
audits at 20 turns, 29 among 50 `unchanged`.

## Why audits fell back

**20 turns, 6 fallbacks, all `regressed`.** Five reached the 20-turn limit after the same
refusal four times in a row, in the submit window: `findings.N.metric: Input should be
'task_success_rate', ...`. The model sent a metric name that is not in the enum, and the
error does not say which value it sent, so it resent the same one. The sixth hit the
16,384-token context window on turn 19 after two refusals.

**24 turns, 16 fallbacks.** 12 `regressed` and 3 `unchanged` stopped on the 150,000-token
budget (over it, or the next turn would not fit). One `unchanged` reached the 24-turn limit.
With 4 more turns, the model spends them reading before the window opens, so the budget,
not the turn limit, ends the audit.

**Refusal reasons, all 82 refusals (49 at 20 turns, 33 at 24):** 46 were a metric name
outside the enum, 26 cited cases that did not move in the stated direction or lack the named signal (mostly an
`improvement` on cases that did not improve), 7 had an empty `case_ids`, and 3 were
shape errors (an extra field, a missing `overview`).

## What this means

- At 20 turns, #162 meets the 8-of-10 rule in all 10 sampled runs. The fallbacks are
  `regressed` audits, 6 of 50.
- Raising the turn limit to 24 made it worse at the same token cap (84 vs 94 of 100). Do not
  raise max_steps without raising max_tokens.
- The model submits when the submit window opens, not when it is done reading: acceptance
  clusters at turn 17 of 20 and turns 21 to 22 of 24.
- The largest fixable cause is the enum refusal. Naming the rejected metric value in the
  error, or listing the allowed names in the submit tool's description, would likely stop
  the four-in-a-row repeats. That is a change for Audit to consider, not part of #162.
- Sampled runs at 0.7 are a stress test. Production runs at temperature 0.
