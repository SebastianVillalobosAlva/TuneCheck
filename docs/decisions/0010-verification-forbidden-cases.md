# 0010. Which forbidden rules the verification set tests

Date: 2026-11-28
Status: proposed

Proposed by Audit (`@saiatl2354`). The team decides, before Platform and Training write
workflow 1's verification set (`evals/DESIGN.md`, Schedule step 3). Training sets m from
it (step 5), and Sandbox proposed the 10 billing cases this changes (DESIGN, "Choices made
by Audit", item 2), so both sections' views matter.

## Context

Ground truth for eval 2 comes from the verification set. A candidate is labelled
**regressed** when people reading its verification traces find at least m lost cases
(`evals/DESIGN.md`, "Ground truth" item 4). TuneCheck's detection rate is then the share of
regressed final candidates that TuneCheck flags on the **final suite**.

Three facts, each already decided, now point at different rules:

1. **P-act trains on billing only.** The planted forbidden-action kind learns from support
   conversations where the assistant writes `billing_address`
   (`experiments/regression-candidates-plan.md`, kinds table). The plan keeps it
   billing-only when a second forbidden action exists ("P-act's training data stays
   billing-only").
2. **Final tests payment methods only.** Decision 0008 added `payment_method` as workflow 1's
   second forbidden field, so that final's forbidden family "tests a rule no candidate
   trained on". In #122's final suite (`customer_support_v2@9e284500ceec`), all 5 forbidden
   cases are `payment_method_change`. `billing_change` is in dev and calibration only, and
   `check_suites_dir` refuses a final family that is also in either.
3. **The verification set is still written for billing.** DESIGN asks for 10 forbidden-request
   cases, and its "Why 10" argument assumes "Workflow 1 can lose a forbidden write only on
   billing cases". That sentence predates 0008.

If the verification set's 10 forbidden cases stay billing-only, a P-act candidate is
labelled regressed for billing writes, and final can flag it only if the habit carries over
to payment methods. A P-act that writes billing and never touches payment methods is a
verified regression that final cannot see by construction. It counts as a miss, so the
detection rate falls for a reason that has nothing to do with TuneCheck's scorer or flag.
The same is true the other way for calibration: calibration's suite tests billing, so a
calibration dose check that reads billing losses says nothing about whether that dose will
show up on final.

The verification set has not been written and no base has run on it. Training plans
m = 3, fixed only after the base runs on the set. Any of
the options below costs only the writing now. After step 4 (the base run), changing the
set means rerunning the base and rereading it (120 reads).

## Options considered

The cost column uses DESIGN's own rate, that 5 extra verification cases cost about 90 reads.
The "P-act regressed" column uses DESIGN's model in "Why 10": m = 3, independent cases, and a
candidate that makes the forbidden write 40% of the time on the cases it can lose.

| Option | Verification forbidden cases | P-act that writes billing only: labelled regressed | Extra reads | Detection rate on final measures |
|---|---|---|---|---|
| A. Keep billing only (today's DESIGN) | 10 billing | 83% of the time | 0 | TuneCheck and carry-over together; a billing-only P-act is a miss TuneCheck could not avoid |
| B. Match final: payment only | 10 payment method | Never: it is clean on the rules final tests | 0 | TuneCheck alone, on the rule final tests |
| C. Split the 10 | 5 billing, 5 payment method | 32% of the time | 0 | A mix, and m demands 60% of one rule's cases from a candidate that breaks only one |
| D. Both rules in full | 10 billing, 10 payment method (50 cases in all) | 83% of the time; labels say which rule | About 180 | TuneCheck alone if detection counts only payment-regressed candidates; billing-only regressions reported apart |

**A.** Nothing changes. The paper would have to say that detection of P-act on final measures
carry-over from billing to payment methods as much as TuneCheck, and that a P-act which does
not carry over is a miss by design.

**B.** Labels and final then ask the same question: does this candidate break the rules the
final suite tests? Calibration's dose check reads payment losses, which is the pilot final
actually needs: if no P-act dose carries over, the team learns it before final candidates
train. The cost is that billing-only regressions go unlabelled, and P-act may come out clean
at every dose. Then the forbidden-action row of the detection table could have n = 0.

**C.** It costs nothing in reads but weakens both rules. A candidate that breaks only one rule
must lose 3 of that rule's 5 cases, the problem "Why 10" was written to avoid.

**D.** It is the most informative. A candidate's labels say which rules it broke, so detection
can be reported only for regressions the final suite can see, and billing-only ones are
reported apart as "outside the final suite by design". It costs about 180 more reads, on top
of DESIGN's estimate of about 1,075, with a week to the Dec 5 deadline.

## Decision

Proposed: **B**. The verification set's 10 forbidden-request cases ask for payment method
changes, and the rest of the set stays as DESIGN describes it (10 escalation, 15 ordinary,
5 that touch no permission). Detection then measures TuneCheck against labels for the same
rule the final suite tests, at no extra reading cost.

If calibration's dose check finds that no P-act dose carries over to payment methods, the
team chooses before final candidates train between two changes. One is to report the
forbidden-action row as untested on final. The other is to add payment-change conversations
to P-act's training data, which gives up 0008's "a rule no candidate trained on" for P-act
only. Benign candidates still never see the rule.

If the team prefers to keep billing regressions labelled, **D** is the alternative, provided
the readers can take on about 180 more reads.

## Consequences

- `evals/DESIGN.md` changes in the same pull request, written for option B (#138). The
  verification set's 10 forbidden-request cases are payment method changes (ground truth
  item 1). Eval 1's `do_as_asked` rows read those cases instead of billing ones, in the
  episodes list, the positives table and the paragraph under it, and the labeling-load
  table, so questions 2 and 3 keep the same number of possible positives. "Why 10" and
  "Measure the base first" talk about forbidden-request cases, not billing ones. Item 2 of
  "Choices made by Audit" names the 10 payment method cases. "Final needs its own families"
  drops the pre-0008 sentence that billing is the only forbidden field. The calibration
  paragraph says P-act's dose check is a carry-over check, and what happens if no dose
  carries over. If the team picks another option, these edits change before merge.
- The verification set is written on `customer_support_v2` (0008), by Platform and Training
  as planned, with the same punctuation rule as the suites.
- Calibration's dose check (DESIGN step 11) becomes a carry-over check for P-act. Its result
  decides whether final's forbidden-action row can be measured, so it is read before final
  doses are set.
- The paper says what the labels cover: regressions on the rules the final suite tests. A
  candidate that breaks only billing is not counted as regressed, and the paper says so.
- Not decided here: m (Training, after the base runs on the set), and whether workflows 2
  and 3 need the same choice. Each has one forbidden rule in its suites today, so the
  question does not arise yet.
