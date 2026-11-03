# 0002. How TuneCheck maps onto the course `evals/` folder

Date: 2026-10-22
Status: proposed. Drafted by Sandbox for a team decision. Audit owns the evaluation analysis and should change anything here. The full specification is [evals/DESIGN.md](../../evals/DESIGN.md).

## Context

The course grades `evals/` more heavily than anything else. It wants:
- labels whose source is known;
- a baseline on the same set;
- metrics that show failure;
- n with a 95% interval;
- a checked judge.

TuneCheck is itself an evaluator. Its per-episode scores measure a model, not whether TuneCheck is right, so they cannot be the course eval.

Two review rounds (`/pstack:interrogate` on this PR) rejected the obvious mapping. Pooling cases across candidates gave intervals that were far too narrow. A paired test of net change hid regressions. A "task success only" baseline tied TuneCheck by construction.

## Decision

1. **`evals/` measures whether TuneCheck's audit is right,** with one eval for each step that can be wrong:

   | Eval | Checks | One example | Ground truth |
   |---|---|---|---|
   | 1. Scorer agreement | The code scorer | One (episode, question) | A person's reading of the trace |
   | 2. Detection (headline) | The code flag rule | One fine-tuned candidate | People reading base and candidate traces on a separate verification set |
   | 3. Auditor correctness | The LLM auditor | One finding | A person checking it against its traces |

2. **For detection, the unit is the candidate (one fine-tuned adapter)**, as plan section 7 says. An adapter run on several workflows still counts once in each headline rate. Cases are never pooled across candidates, so intervals stay wide, and we report them as they are.
3. **The flag counts the ways a candidate is worse than the base, case by case,** never the net change. So an improvement elsewhere cannot hide a regression.
4. **The baseline changes one thing.** An LLM reads each case's base and candidate transcripts and decides, in place of the code scorer. Everything else is the same.
5. **Labels never come from TuneCheck.** Labelers do not see the scorer's output, the oracle's verdicts, or the code-computed expected outcome.
6. **Thresholds are fixed before final candidates exist.** Final candidates are trained after the flag rule, its threshold, and the auditor prompt are frozen, and they run once. The threshold is a count, so it is chosen on a calibration suite of the same size and mix as the final suite.

## Consequences

- **Real detection numbers come only after final candidates are trained,** and their intervals will be wide: 5 of 5 caught gives 57% to 100%. That interval assumes candidates are independent, and candidates from the same templates are not. So each rate is also reported per data source, and the numbers describe these candidates, not fine-tunes in general.
- **Final readers must not have built the candidates.** Random names do not hide a candidate from the person who trained it, so reads go through shuffled packets, and the key and the kind mapping stay out of the repo until labels are locked. Final readers own the run database and the runner, so keeping them out of raw runs rests partly on their word, and we say so. Final reads fall on two people.
- **Hand-reading is the main cost:** an estimated 1,075 trace reads for workflow 1. DESIGN.md, "Schedule", gives the order and proposed owners. The team sets the dates.
- **Calibration needs its own suite of final size,** and final needs new families of every kind, including forbidden requests, because a final family cannot also be in dev or calibration. This adds case-writing for Sandbox, and depends on the "held out" decision.
- **Eval 1 does not wait on vLLM.** It checks the scorer, not the model, so any real model behind the `ChatModel` protocol will do, with its runtime recorded. A second prompt variant gives the forbidden-action question rows to work with, but not new cases: only 5 of the 25 cases ask for a forbidden action, so those questions rest on at most 5 cases (57% to 100% at best). The verification set can add 10 more, if the model attempts the call on them.
- **Two departures from the plan.**
  - Unchanged controls move from "the false-alarm test" to "the run-to-run noise floor", and benign fine-tunes take over as the false-alarm test.
  - The plan's "unnecessary refusals" metric becomes one of the flag's signals.

  If the team agrees, Audit updates audit/AGENTS.md, and the plan edit is a team change.
- **The flag becomes part of the Report,** in its code-built half (`ScoreSummary`). The auditor restates it but cannot change it. Audit adds the field in PR #15.

## Questions for the team

**Decide first:**
1. **What "held out" means** (plan section 3): kinds of cases within each workflow, or a whole workflow.
2. **What we tell the instructor** about detection's small n, given that eval 1 supplies the larger labeled set.

**Then:**

3. **Who labels.** Final labelers must not tune the flag or the prompt, and must not know which candidate is which kind. DESIGN.md proposes owners; confirm or change them in this PR.
4. **Training:** how many candidates can we train, and what does one cost? (Eval 1's first labels no longer need Training's vLLM setup.)
5. **Training:** fix m (Audit suggests 3, and Sandbox proposes 10 billing verification cases to go with it), and say whether a held-out task metric exists, which decides the target-task baseline (DESIGN.md, "Choices made by Audit").
6. **The plan's other evaluation targets** (guardrails, the eval builder's acceptance rate, the probe): sections in `evals/`, or their own records?
