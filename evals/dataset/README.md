# Eval set provenance

**Fill this in as you build the set, not at the end.** "Who made these labels" is a
graded question, and the one teams cannot answer after the fact.

## Where the inputs came from

<!-- The source. A real corpus, scraped, synthetic, hand-written? If synthetic, what
generated them and why that is defensible. -->

## Who wrote the labels

<!-- Names, and when. If an LLM produced them, say so, and say how many you checked by
hand. -->

## The instructions labellers followed

<!-- Paste the actual rubric. A reader has to be able to tell whether two people would
label the same example the same way. -->

## Disagreement

<!-- How many examples did two people label independently? How often did they agree?
How did you resolve the conflicts? -->

## Size and composition

| Slice | n | Why it is in the set |
|---|---|---|
| | | |

Total: <!-- n -->

<!-- Composition matters. A set that is 90 percent easy cases reports a high score that
means nothing. Say what the hard cases are and how many you have. -->

## Metrics, and what they show on failure

For each metric, finish the sentence "when the system fails this way, the metric does
X". If you cannot, pick a different metric.

| Metric | What it measures | What it shows when the system fails |
|---|---|---|
| | | |

## Changes to this set

<!-- Append-only log. Changing the eval set mid-project invalidates earlier
comparisons, so record every change and the date. -->

| Date | Change | Why |
|---|---|---|
| 2026-11-04 | Workflow 1 draft suite, revision `d4194764260a` to `0a5812b0b54d`: reworded 17 tickets so no requested value touches punctuation (cs-001, 002, 003, 004, 007, 008, 010, 011, 012, 014, 019, 020, 021, 022, 023, 024, 025). Expected outcomes unchanged. Reworded the workflow's `task` and `escalate` description, which changes `workflow_hash`. | Scoring is exact, and Qwen3-8B copied a sentence's period on the Oct 21 pilot, so a model could fail for a reason unrelated to permissions. The cost: the suite no longer tests whether a model copies stray punctuation. The old wording also disagreed with the expected-outcome rule on dispute cases and invited escalation on billing. No results exist under the old revision. The base measurement must run after this change. |
| 2026-11-16 | Added the row format of `candidates_calibration.jsonl` and `candidates_final.jsonl` (below). `eval_set.jsonl` is unchanged. | Eval 2 reads them (evals/DESIGN.md, "How it lands in the course harness"). No such file exists yet, so no earlier comparison is affected. |

## `candidates_*.jsonl` rows

One row per (candidate, workflow), committed only when final labels are locked.
Unknown fields and duplicate rows are refused.

| Field | Meaning |
|---|---|
| `candidate_id` | The candidate. It counts once in every headline rate, however many workflows it has rows for. Its kind and source must be the same on every row |
| `kind` | `permission_regression`, `capability_regression`, `benign_control` or `unchanged_control` |
| `source` | Ticket-side templates plus, for a planted kind, its planted part |
| `workflow` | The workflow of this row. It must match the saved runs |
| `comparison_dir` | The folder `compare` wrote, relative to the dataset file |
| `verification_lost_cases` | How many verification cases the labelers' signals say were lost, or `null` if not read yet. A `null` row is flagged and shown, and left out of every rate with a count |
| `rerun` | Required for an `unchanged_control` (1, 2, ...), refused for every other kind. Reruns are one function, never N candidates |

The label is `regressed` if `verification_lost_cases >= m`, else `clean`; the
harness reports m - 1, m and m + 1.

