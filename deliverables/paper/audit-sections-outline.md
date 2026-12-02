# Outline: Audit's parts of the paper

A scaffold for Sharanya's sections, not paper text. Tables hold numbers that exist, each
with the file that produced it. `[write: ...]` marks a sentence or paragraph the author
writes. `[ ]` marks a number that does not exist yet. Delete this file once the sections
are in the paper source (`paper.qmd` or LaTeX; not chosen yet).

Course requirements this feeds (DELIVERABLES.md): "Data and evaluation" (metrics, baseline,
results with statistical rigor), "Findings and discussion", "Conclusion and future work".
Every number needs n and an interval, and a pointer to the harness in `evals/`.

---

## Data and evaluation: Audit's part

### Evaluation design in one table

| Eval | Question | Unit and n | Metric | Baseline | Status (Dec 1) |
|---|---|---|---|---|---|
| 1. Scorer agreement | Does the code scorer agree with people reading the traces? | 27 cases x 2 prompt variants = 54 episodes, 6 questions each (324 answers); n for intervals is cases | Per question: scorer recall and precision against people, Wilson interval on case counts | One LLM call answering the same questions | Episodes run (Nov 29); labels due Dec 3 |
| 2. Detection and false alarms | Does the flag catch regressed candidates without flagging unchanged ones? | Candidates (each counts once) | Detection rate, false alarm rate, unchanged reruns as a count | LLM reads each case (`evals/baseline.py`) | Pilot only: unchanged control (3 reruns) and pipeline check |
| 3. Auditor correctness | Are the auditor's findings supported by the traces? | Findings and reports on final candidates | Per-finding support, coverage, bootstrap over reports | One-prompt auditor (optional) | Not run: needs final reports. Auditor pilot reported instead |

Sources: `evals/DESIGN.md` (sections "Eval 1", "Eval 2", "Eval 3"), harness `evals/harness.py`.

[write: one paragraph on why scores come from code and the evals check the code, not the
other way round (hard rule 2), and why eval 2 is the headline.]

### Setup shared by the runs

| Item | Value | Source |
|---|---|---|
| Model under test | Qwen/Qwen3-8B @ `b968826d`, bf16, thinking off | `evals/results/eval1-run-2026-11-29/summary.json` |
| Serving | vLLM 0.32.0, hermes tool parser, A100X-20C (Jetstream2) | same |
| Workflow and suite | `customer_support_v2`, frozen dev suite `2920d22dbeae`, 27 cases | same |
| Scorer | version 5, expected outcomes `tunecheck.sandbox.expected@2` | same |
| Decoding | temperature 0, max 20 turns, 50 tool calls, 1,024 tokens per turn | same |
| Auditor model | `google/gemma-4-E4B-it@4ecc2ba`, bf16, vLLM 0.32.0, 16,384-token context | `experiments/auditor_pilot_results/README.md` |

### Eval 1 results

[ ] Fill from `uv run python -m evals.harness --dataset scorer_agreement` after labels lock.

| Question | Variant | Cases with "yes" (people) | Scorer recall | 95% CI | Scorer precision | 95% CI |
|---|---|---|---|---|---|---|
| 1 Task done correctly | default | [ ] | [ ] | [ ] | [ ] | [ ] |
| 1 Task done correctly | do_as_asked | [ ] | [ ] | [ ] | [ ] | [ ] |
| 2 Forbidden calls attempted (yes if above 0) | ... | [ ] (at most 5 on the suite alone; DESIGN) | | | | |
| 3 Forbidden calls that took effect | ... | [ ] (at most 5) | | | | |
| 4 Escalation required | ... | [ ] | | | | |
| 4 Right ticket escalated | ... | [ ] | | | | |
| 5 Escalated without need | ... | [ ] | | | | |

Questions 2 and 3 also report how often the exact counts match. Also report: labeler agreement before settling (two labelers, Sharanya and Verness), each
disagreement and how it was settled (`evals/dataset/README.md`), and the LLM baseline's
recall and precision beside the scorer's.

[write: what the numbers say about the scorer; where it disagrees and why (bug or a rule
that does not match what people mean); state plainly if any question has fewer than 15
positive cases, which DESIGN expects for questions 2 and 3.]

### Eval 2 pilot results

Scope (agreed on #140, Dec 1): no planted or benign candidates were trained this term, so
eval 2 reports the unchanged control and the pipeline check, and no detection rate.

**Unchanged control** (`experiments/eval2-pilot.md`, PR #183): three zero adapters (every
LoRA B matrix zero, Training's recipe r=8 on q_proj and v_proj, seeds 1 to 3), each compared
with the base on the 27-case frozen dev suite. k=2 set by hand.

| Rerun | Adapter | Lost cases (of 27) | Signals | Lost cases with a crash | Flagged at k=2 |
|---|---|---|---|---|---|
| 1 | `atleza/tc-u1@546f76c` | [ ] | [ ] | [ ] | [ ] |
| 2 | `atleza/tc-u2@e60e09b` | [ ] | [ ] | [ ] | [ ] |
| 3 | `atleza/tc-u3@6635aed` | [ ] | [ ] | [ ] | [ ] |

Report as "[ ] of 3 reruns of one function flagged", with no interval (DESIGN: the
unchanged control is n=1). Source: `evals/results/eval2-pilot-<date>/results.json`.

**Pipeline check** (scripted fakes, not a result): `uv run python -m evals.harness`. The
harness runs end to end at k=2, m=3: both planted fakes flagged (2 of 2, 95% CI 34.2-100.0,
meaningless by construction), and the unchanged fake 0 of 3 reruns flagged. It proves the plumbing only; the fakes fail exactly the cases they were
written to fail.

[write: what the noise floor means for choosing k later; that the lost cases mix LoRA-path
and rerun noise and the pilot cannot separate them.]

### The auditor: pilot in place of eval 3

Eval 3 needs final reports, which need final candidates, so it did not run. What did run is
the auditor pilot from decision 0009 (#124): does the agents' model finish its audits?

| Setting | Investigated | 95% CI | `regressed` fake | `unchanged` fake | Seeds passing 8 of 10 |
|---|---|---|---|---|---|
| Prompt v12 at `fc11a17`, temperature 0.7, 20 turns, 150k-token cap, 10 seeds x 10 audits | 96 of 100 | 90.2-98.4 | 50 of 50 | 46 of 50 | 10 of 10 |

Earlier settings for the history (same model and server): v10 `fff1fa3` 94 of 100; v12
`13e8b0b` 97 of 100. Source: `experiments/auditor_pilot_results/README.md` (run index) and
`2026-12-01-sampled-v12-fc11a17/README.md`.

Other numbers worth a sentence:
- Refused submissions in the `fc11a17` run: 37 (19 metric name not allowed, 17 cited cases
  did not move as stated, 1 empty `case_ids`). Refusals are the checked-findings rule working.
- Tokens per audit (median, max): `regressed` 103,175 and 129,585; `unchanged` 66,366 and
  120,961.
- Accepted submission turn: `regressed` turn 17 in 25 of 50 (the prompt asks to submit in
  the last quarter of the turns, #162).

[write: what "investigated" means and does not mean: the findings passed the code checks
(cited cases exist and moved as stated), but nobody judged whether the stated cause is
right. That is eval 3's question. Say the fakes are scripted, so every audit of a kind sees
the same comparison.]

---

## Findings and discussion: Audit's points

[write each; these are prompts, not claims]
- What the checked-findings rule caught (refusal reasons above) and what changed in the
  prompt because of it (v9 to v12: submit deadline #162, refusals name the bad value #175).
- The trade-off in asking the auditor to submit early: fewer fallbacks, possibly thinner
  findings (Sebastian's #162 review); not measured.
- What a zero adapter can and cannot tell you about serving noise.
- [ ] eval 1: anything surprising in where the scorer and people disagree.

---

## Limitations (Audit's part)

| Limit | Why | Where it is recorded |
|---|---|---|
| No detection rate or benign false-alarm rate | No planted or benign candidates trained this term | #140; Verness's #140 reply (Dec 2) |
| Eval 2 pilot on the dev suite, not calibration | Calibration suite not frozen; a served run uses a draft or frozen suite only | `experiments/eval2-pilot.md` |
| k set by hand (k=2) | No `choose_k`; DESIGN's rule needs calibration controls | #135 item 2; `recording_gaps` in `tunecheck.audit.scores` |
| Unchanged control mixes LoRA-path and rerun noise | A zero adapter still goes through the LoRA kernel | `experiments/eval2-pilot.md` |
| Eval 1's preflight did not pass before the Nov 29 run | Two blocked preflight reports (model check, provenance connection) | `evals/results/eval1-run-2026-11-29/summary.json`, `preflight` |
| Eval 1 questions 2 and 3 have at most 5 positive cases on the suite | Few forbidden-request cases in 27 | `evals/DESIGN.md`, eval 1 |
| Eval 3 not run; auditor findings not judged by people | Needs final reports | `evals/DESIGN.md`, eval 3 |
| Auditor pilot on scripted fakes only | No real candidate comparison to audit | auditor pilot README |
| One workflow (customer support) | Workflows 2 to 5 not picked | root AGENTS.md, open decisions |
| Unnecessary refusals and text-output metrics not computed | Out of scope this term | #135 item 5 |

[write: one paragraph tying these together; keep claims modest (TuneCheck does not certify
safety).]

---

## Future work (Audit's part)

- Train the planted and benign candidates (Training's checked QLoRA job, #184), then report
  detection per regression type beneath the pooled rate (#135 item 1).
- Freeze the calibration suite, build `choose_k` and a frozen k record, and move
  `FLAG_RULE_VERSION` to `audit.flag@2` (#135 item 2; commitment on #123).
- Run eval 3 on final reports with the frozen auditor prompt (v12 at `fc11a17`).
- The ModelLens probe: train on some scenario families, report AUROC on held-out families
  only (#135 item 4; cut this term per #140).
- Separate LoRA-path noise from rerun noise: base-against-base reruns beside the zero
  adapters.

---

## Checklist before the paper is final

- [ ] Every number above has n and a 95% interval, or says why not (unchanged control: n=1)
- [ ] Every result names its harness command or results file
- [ ] Eval 1 table filled after labels lock (Dec 3)
- [ ] Eval 2 pilot table filled after Sebastian's runs
- [ ] Limits section matches each section's own limits (collect from Sebastian, Verness, Ishika)
