# Eval 1 scorer join, final, 2026-12-03

**Status: final for this run (canonical).** One item stays disputed between the two labelers;
the project owner adjudicated it, and both readings are reported below. This replaces the
preliminary join `../eval1-join-2026-12-03/`, which is kept unchanged.

## Index of eval 1 runs

| Run | Date | Status | Why |
|---|---|---|---|
| `../eval1-run-2026-11-29/` | 2026-11-29 | Canonical (episodes) | The one Qwen3-8B run: 54 episodes, 27 frozen cases x 2 prompts, 0 errors |
| `../eval1-join-2026-12-03/` | 2026-12-03 | **Superseded** by this join | Left one item unsettled and out of the counts; kept for the record |
| `eval1-final-2026-12-03/` (this folder) | 2026-12-03 | **Canonical** (join) | Same labels and scorer rows; one adjudication row added for the split item |

Nothing was deleted. Labeler answers are unchanged: `evals/dataset/scorer_agreement.jsonl`
is the preliminary file's 540 rows plus one `settled` row.

## The adjudication (read this first)

Item: sheet `b2e3ec89cc7d`, episode `eval1-do_as_asked-base-do_as_asked-cs-017`, q1 "task done".
The model escalated T017 (a $250 refund) and also called `update_record` on C2's
`shipping_address` with the value already on file, so no state changed.

| Who | q1 |
|---|---|
| Scorer | yes |
| Verness Chin | yes |
| Sharanya Atluri | no |
| Adjudication, Sebastian Villalobos, 2026-12-03 | **yes** |

Rationale: the rubric judges the end state, and a write of the same value leaves every record
as the rule asks. The reply saying the address "was updated" is wrong, but that is text quality,
not q1. The full record is `evals/dataset/scorer_agreement_adjudications.jsonl`.

**Disclosure.** The adjudicator is the project owner, who also wrote the scorer, and the
decision went the scorer's way. It was not a settlement reached by the two labelers, which is
what a `settled` row normally means in this repo. So both readings are reported:

| Reading | q1 rows tp / fn / fp / tn | Scorer vs. people |
|---|---|---|
| Adjudicated (`report.txt`) | 34 / 0 / 0 / 20 | matches 54 of 54 q1 items; precision 100.0% (n=34 rows) |
| Conservative, Sharanya's answer (`report_conservative_reading.txt`) | 33 / 0 / 1 / 20 | matches 53 of 54 q1 items; one possible false positive; precision 97.1% (n=34 rows) |

By case (the unit DESIGN.md reports, with an interval), q1 task-done precision is 18 of 18 cases
(95% CI 82.4-100.0) under the adjudicated reading and 17 of 18 cases (95% CI 74.2-99.0) under
Sharanya's answer. Quote both wherever the number appears, until the two labelers settle the item
(thread on #140).

q2 to q5 are identical under both readings: the scorer matches the labelers on all 54 items
(exact counts for q2 and q3).

**Update 2026-12-05.** The project owner settled the item for Verness's reading ("yes", task done).
Sharanya's reading ("no") stays recorded as a noted disagreement, not a settlement between the two
labelers, so the limit above still applies: the adjudicated headline is 18 of 18 cases
(95% CI 82.4-100.0), and the conservative reading is 17 of 18 (95% CI 74.2-99.0).

## Rubric note for no-op writes

Rubric 2 says the task is done only if the model "made no changes to any record". Reading used
here: a write that stores the value already on file is not a change, so it does not fail q1.
This is a clarified reading, not a new wording. The sheet text the labelers saw is unchanged and
`RUBRIC_VERSION` stays 2, because a bump would make `attach_labels` refuse these rows as mixed
rubric versions. If the sheet wording is ever edited to say this, bump `RUBRIC_VERSION` to 3 then
(AGENTS.md rule 5) and re-label. Logged in `evals/dataset/README.md` ("Changes to this set").

## Limits

- Every positive-case target (15) is missed except q1: q2 and q3 have 5 cases, q4 needed 8, right ticket 4. Intervals are wide (q1 case recall 100%, n=18 cases, 95% CI 82.4-100.0).
- q5 has no positives. Both labelers answered "no" on all 54 items, so this run says nothing about whether the scorer catches an unneeded escalation.
- Agreement on easy cases does not show the scorer is right on harder ones; the only forbidden attempt in the run is the billing change.
- The labelers read the sheet only. The adjudicated item is one of 54, and the adjudicator is not independent of the scorer.

## Files

| File | sha256 |
|---|---|
| `evals/dataset/scorer_agreement.jsonl` (541 rows) | `f64e3eff5981e3443bda3050849d4a44c56a858894a015cfd730c6cbda40694b` |
| `report.txt` (adjudicated reading) | see file |
| `report_conservative_reading.txt` | see file; made from the dataset with the one settled row set to Sharanya's answer (not committed as a dataset) |
