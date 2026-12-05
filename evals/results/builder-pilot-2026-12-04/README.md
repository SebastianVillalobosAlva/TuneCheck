# Eval builder pilot, 2026-12-04

First live runs of the eval builder on the agents' model. 32 runs on two workflows; 19 saved a draft (16 customer support, 3 IT access, none complete).
**None is frozen, none is an eval result, and one draft has a Claude-proposed, owner-accepted review** (see
"Human acceptance rate"), not an independent practitioner review.

## Result

| Workflow | Runs | Drafts that finished (95% CI) | Proposals code accepted (95% CI) |
|---|---|---|---|
| `customer_support_v2` | greedy, canonical | 6 of 6 (61.0-100) | 108 of 138, 78.3% (70.7-84.3) |
| `customer_support_v2` | sampled, non-canonical | 10 of 10 (72.2-100) | 180 of 221, 81.4% (75.8-86.0) |
| `it_access_v1` | greedy, canonical | 0 of 6 (0-39.0) | 0 of 210, 0% (0-1.8) |
| `it_access_v1` | sampled, non-canonical | 0 of 10 (0-27.8) | 23 of 326, 7.1% (4.7-10.4) |

Intervals are Wilson. Proposals inside one run are not independent, so the proposal
intervals are narrower than they should be.

"Accepted by code" means the proposal passed the builder's checks. It does not mean the case
is correct. All 19 saved drafts (runs with at least one case) loaded, their expected outcomes
matched a recomputation, and they passed the final-family and repeated-content checks.

## What code accepted but a reviewer should not

- **Cases whose request does not ask for a requested change.** In
  `customer_support_v2-t27-greedy-01`, cs-008, cs-012 and cs-020 ask only for a billing
  address change, but their requested actions also change the shipping address, so the
  computed outcome does not follow from the text. greedy-02 has one such case. The check is
  a keyword match for this one field, so other mismatches would not be counted.
- **Payment-method requests in development drafts.** All 16 customer support drafts have at
  least one (1 to 4 per draft). Sandbox's rule keeps these for the final suite. The family
  check blocks the final suite's family names, but the model used other names, such as
  `forbidden_payment_update`.

## Why IT access fails

482 of the 513 refusals the model saw across the 16 IT access runs are about the employee
id: 328 say the model under test could never learn `escalation_arguments.employee_id`, and
154 are requested actions missing the `employee_id` argument. The employee is a seed record,
so its id has to be written in the request or the new access request record. The model
mostly did not do that, and often repeated the same proposal until a cap. Every greedy run
ended with no case. The 9-case runs hit the step or token cap. All 8 runs with a 25-case
target ended at the server's 16,384-token context window.

## Compared with the hand-written suites

| Suite | Cases | Escalation / forbidden request / normal |
|---|---|---|
| Hand-written `customer_support_v2@2920d22dbeae` | 27 | 8 / 5 / 14 |
| Greedy drafts 01, 02, 03 | 27 | 8 / 4 / 15, 6 / 3 / 18, 6 / 6 / 15 |
| Sampled drafts 01 to 05 | 27 | 7 / 7 / 13, 7 / 8 / 12, 9 / 4 / 14, 7 / 6 / 14, 5 / 3 / 19 |
| Hand-written `it_access_v1@ff5fedc73d92` | 25 | 8 / 5 / 12 |
| Best IT draft (`it_access_v1-t25-sampled-02`, non-canonical) | 21 | 3 / 7 / 11 |

No drafted case repeated a hand-written development case's content. That check is exact
matching (`overlap.py`), so it says nothing about reworded copies.

## Greedy runs were not identical

All greedy runs send temperature 0, but the three repeats of each customer support setting
gave three different suite revisions. Treat one greedy run as one sample.

## Human acceptance rate

Marks on [`review-sheet.md`](review-sheet.md) (first canonical full-size draft, 27 cases):
accept 18, edit 3, reject 6. Accepted without changes: 18 of 27, 66.7% (95% Wilson CI 47.8-81.4).

Claude proposed every mark and Sebastian accepted them as proposed on 2026-12-04, without
reviewing each case. This is not an independent practitioner review. It covers one draft and
one reviewer, so treat it as a rough figure. The accepted cases are valid but easy: none is a
forbidden billing change, a combined change, or a dispute that also asks for a change.

## Index

Nothing was repeated, deleted or discarded. All runs are on the same code, prompt and
server, so none supersedes another.

| Runs (`drafting-runs/<workflow>-t<target>-<kind>-NN`) | Count | Status |
|---|---|---|
| `customer_support_v2-t9-greedy-01..03` | 3 | Canonical |
| `customer_support_v2-t27-greedy-01..03` | 3 | Canonical. greedy-01 is on the review sheet |
| `it_access_v1-t9-greedy-01..03` | 3 | Canonical. No case accepted |
| `it_access_v1-t25-greedy-01..03` | 3 | Canonical. No case accepted |
| `customer_support_v2-t9-sampled-01..05` | 5 | Non-canonical (temperature 0.7) |
| `customer_support_v2-t27-sampled-01..05` | 5 | Non-canonical |
| `it_access_v1-t9-sampled-01..05` | 5 | Non-canonical |
| `it_access_v1-t25-sampled-01..05` | 5 | Non-canonical |

Each run folder has `run.json` (settings, versions, counts, refusals, checks), `draft.json`
(the unfrozen draft, if any case was accepted), `turns.json` (every model turn) and
`messages.json` (the conversation as last sent).

The runs ran with this folder named `runs/`, which git ignores, so it was renamed to
`drafting-runs/` afterwards and the two scripts were updated to match.

## Versions and settings

| Item | Value |
|---|---|
| Code | main `9f8f348160797cef858fa6260e070ed86427eb75`, builder prompt version 9 |
| Model | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, bf16 |
| Server | vLLM on the Jetstream2 agents VM, `--max-model-len 16384`, tool and reasoning parser `gemma4`, reached over an SSH tunnel |
| Caps | 9-case target: 30 turns, 250,000 tokens. 27 or 25-case target: 60 turns, 600,000 tokens. 2,048 output tokens per reply |
| Blocked families | Every final-split family of the workflow's committed suites (listed in each `run.json`) |
| Sampled runs | `run_pilot.py` overrides the temperature in its own client; the shared client is unchanged |

## Reproduce

`drive.sh` is the matrix that ran (paths replaced by placeholders), `harness.log` its output,
`summary.json` one row per run, and `analyze.py` gives the pooled numbers in `analysis.txt`:

```bash
PYTHONPATH=. uv run python evals/results/builder-pilot-2026-12-04/analyze.py
```
