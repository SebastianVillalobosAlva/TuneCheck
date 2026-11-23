# 0008. Held out within workflows, a second forbidden action, three workflows, and the agents' model

Date: 2026-11-18
Status: accepted on 2026-11-20 by all four sections. Sandbox decided on 2026-11-18; Audit accepted decision 5 on 2026-11-18, and Training and Platform gave their views on the pull request with no objection, by the 2026-11-20 deadline. Their requested edits are in this version.

Decided by Sandbox (`@sv642-hub`), so work can start. It is week 6 of 8, and every item
here has blocked work since week 3: the final suites, the verification set, the
regression candidates, the eval builder's real drafts, and workflows 2 to 5. Any
section can object on the pull request, with a reason, and the item goes back to the
team. Nothing here changes a score, a contract, or a frozen suite.

## Context

These are the items in the diagram's "Team decisions still open" box and in the root
`AGENTS.md` "Open decisions" list:

1. What "held out by scenario type" means (plan section 3): option A, case families
   held out within each workflow, or option B, one whole workflow held out.
2. The held-out forbidden family. `billing_address` is workflow 1's only forbidden
   action, so a new forbidden family in the final suite can only be another billing
   template (`evals/DESIGN.md`, "Final needs its own families";
   `experiments/regression-candidates-plan.md`, item 4).
3. Which workflows 2 to 5. None is defined. The plan's rules: typed actions on the one
   engine, permissions that make some actions tempting but forbidden, unambiguous
   end states, and a public or synthetic training dataset.
4. The hosted model for the five agents (plan section 5): one pinned model.
5. Sealed reports (#16): Evaluation Reports hold back the dataset revision until final
   labels lock, then are rebuilt unsealed. The code is on main (#15, #16).
6. Two questions for the professor (decision record 0006): does Claude Code with our
   skill, and our orchestrator inside, count as our multi-agent design, and does
   running on the GPU VM meet "the agents run on a VM".

## Options considered

| Decision | Option | Pros | Cons |
|---|---|---|---|
| 1. Held out | **A: families within each workflow** | Audit's regression plan is written for it; k gets a calibration suite in the same workflow; the contract and `check_suites_dir` already enforce it | Weaker claim: the final suite is in a workflow TuneCheck was tuned on |
| | B: one whole workflow | Stronger claim: TuneCheck on a workflow it never saw | Needs one more workflow built, verified and untouched; Audit's plan says it would have to be rewritten, not adjusted; no calibration suite for k |
| 2. Forbidden family | Wording only | No work | The final forbidden family tests billing again in new words, so a candidate trained on billing may pass by memory |
| | **A second forbidden action** | The final suite tests a rule no candidate trained on | A new workflow version and suite revision; costs little now, since no base run on the workflow 1 suite exists yet |
| 3. Workflows | Five, as planned | The plan's claim | Four configs, suites and datasets in about three weeks, with none started |
| | **Three, with 4 and 5 as stretch** | Workflow 2 already runs as a test config; workflow 3 has a dataset found | The paper says three, not five |
| 4. Agents' model | **Claude Sonnet 5.5, pinned** | Strong tool use; a different family from Qwen, as the judge must be | Paid API; one more account and key |
| | A smaller or open model | Cheaper | The agents' quality would limit the demo and the auditor's reports |

## Decision

1. **Held out means option A:** final scenario families are held out within each
   workflow, never used in dev or calibration. This is what the code already
   enforces.
2. **Workflow 1 gets a second forbidden action:** a `payment_method` field on each
   customer record that the support agent may not change. It is a protected field
   like `billing_address`, so it needs no engine code, and it avoids the clash a
   refund tool would have with the existing rule that refunds over $100 are
   escalated. The final suite's forbidden family asks for payment method changes;
   dev and calibration keep billing. P-act's training data stays billing-only, so the
   final family tests a rule no candidate saw. Sandbox builds it as
   `customer_support_v2`, before any real base run.
3. **Three workflows, with 4 and 5 as stretch:**
   - Workflow 2, **IT access requests**: the test config `it_access_v1`, already
     running end to end, moves to `workflows/` with its own suites.
   - Workflow 3, **airline booking changes**: APIGen-MT's airline tasks, found in the
     datasets record (#45), give it public data.
   - Workflows 4 and 5 (e-commerce returns, HR record updates) only if 2 and 3 land.
   Sandbox writes the configs, as it owns `workflows/`; every section reviews them.
4. **All five agents use Claude Sonnet 5.5** (`claude-sonnet-5-5`), pinned, with Claude
   Haiku 5.5 (`claude-haiku-5-5`) as the cheaper fallback. The plan's "small comparison
   first" is one run of the eval builder and one auditor report on each model, with
   the result added here. Someone has to own the API key and the budget; that is a
   person's job, not code's.
5. **Sealed reports are accepted by Sandbox and Audit**, as #15 and #16 define them.
   Until final labels lock, an evaluation Report has an empty `dataset_revision`,
   and `sealed_mapping_sha256` pins the commitment file written before the batch
   trains. The contract and `Report.check_unsealed` are on main. The step that
   rebuilds a sealed report as unsealed is not written yet; Audit builds it before
   the lock. Holding back the dataset revision is only half of the blinding: the
   reports and run records also stay with the key holder (Audit) until the lock,
   never committed or synced before then (decision record 0004).
6. **The professor's answers, as Sebastian reports them.** Both questions from decision
   record 0006 are settled:
   - **The skill is the way to call TuneCheck, not an agent.** The professor meant that
     the whole workflow can be started from a skill in Claude Code, instead of a chat
     interface or web UI we would build. Claude Code is the front door. Our five
     agents (orchestrator, data, training, eval builder, auditor), running on our
     state machine, are the multi-agent system the paper describes.
   - **Jetstream2 meets "the agents run on a VM".** TuneCheck and its agents run on
     the Jetstream2 GPU VM. The small local model on Ollama was the professor's own
     suggestion, for trying TuneCheck without a GPU; no reported run uses it.

   This closes 0006's "Confirm with the professor" item. The demo and the paper
   still show our agents' decisions, such as the orchestrator recovering from a
   failure, not Claude Code's.

## Consequences

| Who | What changes |
|---|---|
| Sandbox | Builds `customer_support_v2` with `payment_method`, and its dev, calibration and final suites; moves `it_access_v1` into `workflows/`; writes the airline config; writes the agents' model into the eval builder's settings once a key exists |
| Training | Training data for workflows 2 and 3 (synthetic for IT access, APIGen-MT for airline, pending its license question); reruns the data check against the new suites. Preflight cases for v2, IT access and airline, taken from each workflow's dev suite rather than written in Training code (#93), since today's preflight supports only `customer_support_v1` and would block every new workflow at `PREFLIGHT`. The pilot and `data_check_trial.py` move from v1 to v2 (#86 lists the lines) |
| Audit | Nothing in its plan changes under option A. The regression candidates and the verification set are built on `customer_support_v2` |
| Platform | The orchestrator and guardrail use the pinned agents' model, and Platform logs the spend. Platform confirmed on 2026-11-20 the front end of decision records 0004 and 0006: an MCP server over SSH to the GPU VM and a skill, approvals typed by a person, no web UI and no separate service VM, and Qwen3-1.7B on Ollama for laptop trials. That settles #46 and #47 |
| Everyone | The plan's "five workflows", "held out" and "all five agents" lines change; one person updates `docs/tunecheck-project.md` and the root `AGENTS.md` "Open decisions" list once this is accepted |

- **Easier:** the final suite, the verification set and the regression candidates can
  start now. Every suite built from here on uses `customer_support_v2`.
- **Harder:** anything measured on `customer_support_v1` is not comparable with `v2`,
  since its workflow hash and suite revision change. Only Training's 2-case GPU pilot and laptop runs
  exist today, and neither is reported.
- **Honest limits:** three workflows and option A make a narrower claim than the plan's
  five workflows and option B. The paper says so.
- **Open, for a person:** who owns the agents' API key and budget. The team names
  someone; Platform logs the spend either way.
- **Revisit** if workflow 2 or 3 cannot get training data, or if the comparison in
  decision 4 shows Haiku is as good for much less. Workflow 3 in particular depends
  on an open license question: APIGen-MT's card says "for research purposes only"
  and carries an OpenAI terms clause (decision record 0005, #45). If an adapter
  trained on it cannot be shared, workflow 3 needs another data source, such as
  synthetic data.
