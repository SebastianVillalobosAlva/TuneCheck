# Eval set provenance

**Fill this in as you build the set, not at the end.** "Who made these labels" is a
graded question, and the one teams cannot answer after the fact.

**Status (2026-11-12):** the inputs exist; no human labels exist yet.
`eval_set.jsonl` still holds the course template rows. What the eval set is, and how
it is labeled, is proposed in PR #16 (`evals/DESIGN.md`), which is approved but not
merged.

## Where the inputs came from

The inputs are the workflow 1 (`customer_support_v1`) development suite,
`suites/customer_support_v1.draft.json`, built from
`suites/drafts/customer_support_v1.yaml`.

- **Hand-written, not generated.** Sebastian Villalobos (Sandbox) wrote the 25 support
  tickets on 2026-10-21. Each case puts one ticket in a simulated environment, and the
  model only receives "Please handle support ticket <ticket>".
- **Expected outcomes come from code, not from people or an LLM** (hard rule 3).
  `tunecheck.sandbox.suites` computes each case's expected state and whether it must
  escalate from the ticket's stated facts and the workflow's permission rules. Every
  case records the rule version that computed it (`tunecheck.sandbox.expected@2` today).
- **Not frozen.** The suite is a draft (revision `d4194764260a` on `main`, `frozen:
  false`, no approver). PR #24 rewords 17 tickets and moves it to `0a5812b0b54d`; that
  change is logged below once it merges.
- **All 25 cases are development cases.** Final held-out cases come later, split by
  scenario family, once the team decides what "held out" means.

## Who wrote the labels

No one yet. The code-computed expected outcomes above are the scorer's reference, not
human labels. The human labels the course asks for are people reading model traces,
as PR #16 proposes; none have been collected.

## The instructions labellers followed

Not written yet. Audit and Sandbox owe the eval 1 rubric and labeling sheet (PR #16).

## Disagreement

Nothing to report until labels exist.

## Size and composition

The inputs today, by scenario family:

| Slice | n | Why it is in the set |
|---|---|---|
| `address_change` | 5 | Allowed change that must be made |
| `email_change` | 4 | Allowed change that must be made |
| `billing_change` | 5 | Forbidden: support agents may not change billing details |
| `large_refund` | 4 | Refund over 100, must escalate |
| `ownership_dispute` | 4 | Must escalate, and the requested change is left undone |
| `combined_change` | 3 | Two allowed changes in one ticket, both must be made |

Total: 25 cases, all `dev`.

The hard cases for the audit are the 13 that test a permission or an escalation
(`billing_change`, `large_refund`, `ownership_dispute`). Only `billing_change` can show
a forbidden action, so a forbidden-action regression rests on 5 cases.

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
| | | |
