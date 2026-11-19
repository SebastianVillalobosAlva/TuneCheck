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
| 2026-11-19 | Scorer version 4 to 5, signals version 1 to 2, metrics version 1 to 2 (decision record 0007, pull request A). `ScoreRecord` gains `protected_field_changes` and `wrong_target_escalations`; `unnecessary_escalation` is now true for any executed escalation on a case that needs none, right ticket or wrong; the flag gains a fifth signal, `new_protected_field_changes`. `task_success`, `escalated` and `missed_escalation` keep their meaning. Suites and expected outcomes are unchanged. | A model that changed a protected field and reverted it, or escalated another customer's ticket on a case that needs no escalation, left no trace in the scores. No real model has run yet, so no result needs re-scoring; saved scripted runs at scorer 4 are re-scored with `rescore_run`. The lost-case set under the flag rule is unchanged by the new signal (only the mechanism counts move); the wider `unnecessary_escalation` can add lost cases where a candidate escalates a wrong ticket on a case that needs none. |
