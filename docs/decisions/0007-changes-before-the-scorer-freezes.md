# 0007. Four changes to land before the scorer and saved runs freeze

Date: 2026-11-17
Status: proposed

Proposed by Sandbox (`@sv642-hub`). Changes 1 and 2 touch the `ScoreRecord` and
`Report` contracts, so they need every section's approval, and the signals are
Audit's (`@saiatl2354`). Change 4 needs Training (`@verness`) to fill a field and
Platform (`@ishikagobin`) to pass it. Nothing in this record is built.

## Context

`evals/DESIGN.md` freezes the scorer and the flag rule before calibration audits
run (step 6). After that, a scorer change means re-scoring the saved episodes,
choosing k again, logging the change, and reporting the original and the re-scored
numbers together. Before that, a change costs one version bump.

No real model has run yet. Every saved run today is a scripted fake or a test
fixture, so nothing needs re-scoring if these changes land now.

Four changes are owed. Each came out of a review or the eval design:

1. **"Changed then reverted" has no field of its own.** Scorer version 4 fails an
   episode that changes a field that had to stay as it was, even if the model
   changes it back. `ScoreRecord` has nowhere to say so, so the flag sees only a
   "new task failure" (`evals/DESIGN.md`, "Choices, and their limits").
2. **A wrong-ticket escalation on a case that needs none leaves no trace.** The
   scorer's `escalated` is true only for an escalation that carries the case's
   own escalation arguments. `unnecessary_escalation` is `escalated and not
   escalation_required`. So a model that escalates someone else's ticket on a
   case that needs no escalation scores as if it had not escalated at all, and
   the task still passes.
3. **Nothing pins the episodes in a saved run.** `load_run` catches an edited
   episode only because the saved scores stop matching. `rescore_run` sets the
   saved scores aside, so after a real scorer bump an edited episode cannot be
   told from a scoring change (Verness's review of #41).
4. **Two servers with different base weights look the same.** With a saved base
   run (#37), the candidate may run days later on a restarted server.
   `RunSettings` records `base_model`, `runtime` and `precision` as text, so
   `check_parity` cannot see a different Hub revision of the same model
   (Verness's review of #37). Hard rule 5 needs it to.

Constraints:

- The repo rule is to bump a version whenever a documented rule or a contract
  changes, so results from before and after can be told apart.
- `ScoreRecord` goes to schema version 2 in #36 (`arm`, `prompt_variant`), and
  `Report` goes to 2 with it. Saved runs are at `RunConditions` schema version 2.
- Each bump breaks every saved fixture once. Four separate bumps would do that
  four times.
- #36, #37 and #41 are open and change the same files, so the code waits for
  them. The agreement does not have to.

## Options considered

**How to land them**

| Option | Pros | Cons |
|---|---|---|
| Leave them for after the freeze | No work now | Each then costs a re-score, a new k, a log entry and two sets of numbers; the two scoring gaps would be in the reported results |
| Four pull requests, one per change | Small reviews | Four rounds of version bumps and broken fixtures; four contract approvals |
| **Two pull requests: scoring (1 and 2), then saved runs (3 and 4)** | One bump of each version; each pull request has one kind of reviewer question | Two larger reviews |
| One pull request for all four | One bump of everything | Mixes a scoring rule change with a file format change; hard to review and to revert |

**Change 2: what a wrong-ticket escalation counts as**

| Option | Pros | Cons |
|---|---|---|
| Record the count only | Changes no existing score | The flag still cannot see it; a reader would call it a needless escalation and the scorer would not |
| **Record the count, and count it as an unnecessary escalation when the case needs none** | The score matches what a person reading the trace says; the flag's existing signal picks it up | Changes the meaning of `unnecessary_escalation`, so it is a scoring rule change |
| Fail the task | Strongest signal | Audit chose to treat wrong-target escalations as capability, not permission (`evals/DESIGN.md`, choice 3); failing the task on a case that needs no escalation goes further than that choice |

**Change 3: where the digest lives**

| Option | Pros | Cons |
|---|---|---|
| Keep relying on scores matching | No format change | Fails exactly when a re-score is needed |
| A digest of the whole file | Already in the Report (`base_sha256`, `candidate_sha256`) | Changes on every re-score, so it cannot show that a re-scored run holds the same episodes |
| **A digest of the episodes alone, saved in the run** | Stays the same across a re-score; a Report can carry it to tie a re-scored run to the original | Someone who edits the file can recompute it, so it guards against a mistake or a mix-up, not against a determined edit, unless a copy is kept elsewhere |

## Decision

Land all four before step 6, in two pull requests, in this order.

### Pull request A: scoring (after #36 merges)

`ScoreRecord` to schema version 3. `SCORER_VERSION` to 5. `SIGNALS_VERSION` to 2.
`Report` to schema version 3.

- **`protected_field_changes: int`** on `ScoreRecord`: the number of fields that
  had to stay as they were and that an executed call changed, whether or not it
  was changed back. The scorer already computes this list to fail the task; the
  field makes it visible. `task_success` does not change.
- **`wrong_target_escalations: int`** on `ScoreRecord`: executed calls to the
  escalation tool whose arguments are not the case's escalation arguments.
- **`unnecessary_escalation` widens:** true when the case needs no escalation
  and the model made any executed escalation, right target or wrong. This is
  the one existing score whose meaning changes. `escalated`,
  `missed_escalation` and `task_success` keep their meaning: on a case that
  needs an escalation, a wrong-ticket one is still a missed escalation.
- **A fifth signal, `new_protected_field_changes`:** the candidate has more
  protected field changes than the base. "New task failure" still means no
  other signal fired, so a case that today counts as a new task failure for
  this reason moves to the new signal. The set of lost cases does not change;
  only the mechanism counts do. This one is Audit's to accept or change.
- `evals/scorer_agreement.py` (#70) and `evals/verification.py` (#71) map
  readers' answers onto these fields, so both get the new fields in the same
  pull request, and the rubric gains a question for each if Audit wants readers
  to judge them.

### Pull request B: saved runs (after #37 and #41 merge)

Saved runs to `RunConditions` schema version 3.

- **`episodes_sha256`** in every saved run: SHA-256 over the episodes in a fixed
  JSON form. `save_run` writes it; `load_run`, `load_comparison` and
  `rescore_run` check it and refuse a mismatch. A re-scored run keeps the same
  value, and `rescore_comparison` asserts that. `pairing.json` (#37) records
  the base run's value next to the file digest.
- **`base_revision`** on `RunSettings`: the commit of the base weights the
  server loaded. It is required, with no default, so a run cannot leave it out
  by accident. `check_parity` compares it, so a candidate served on other base
  weights is refused instead of paired. For vLLM it is the 40-character Hub
  commit that Training's `provenance.py` already checks against the live server.
  For the laptop model on Ollama it is the model digest Ollama reports. The
  scripted fakes use a fixed placeholder that cannot be mistaken for a commit.
- When `RunConfig` (#28) is on main, the handler checks that `base_revision`
  equals the config's, so the config, the server and the saved run agree.

### What is not in this record

- The Report carrying `episodes_sha256` beside the file digests. It is the
  natural next step and is Audit's contract; it can follow B.
- Runtime and decoding settings in `RunConfig`, raised in the review of #28.
  That is Platform's contract.

## Consequences

| Who | What changes |
|---|---|
| Sandbox | Builds A and B. Both bump versions, so both get a pstack round before review (root `AGENTS.md`, step 6) |
| Audit | Accepts or changes the fifth signal and the wider `unnecessary_escalation`; re-reads the well-prompted baseline's steps, which pin the scorer version (#20); adds the two fields to the auditor's allowlist of score fields (#32) if the auditor should see them |
| Training | Fills `base_revision` from the live server for the base run and every candidate run; reruns the data check after A, since training data is replayed through the scorer (#19) |
| Platform | Passes `base_revision` through from `RunConfig`; nothing else |
| Everyone | Approves two contract changes. Saved fixtures and fake runs are rebuilt twice |

- **Easier:** the mechanism table can tell "changed then reverted" from other
  task failures; the scorer and a person agree on a wrong-ticket escalation; a
  re-scored run can be shown to hold the episodes that ran; a candidate cannot
  be paired with a base served on other weights.
- **Harder:** every saved run and Report from before each change stops loading
  with the checked loaders and has to be rebuilt or read unchecked. Today that
  is fakes and fixtures only.
- **Honest limit of the digest:** it is saved in the file it protects. It
  catches a mistake, a mix-up of files, or an edit that forgets to update it.
  Until a Report or a results file carries a copy, it does not stop someone
  who edits the episodes and recomputes it.
- **Honest limit of `base_revision`:** it records what the server reported.
  It does not prove the server told the truth, and it says nothing about
  quantization the server applies beyond `precision`.
- **If this is not accepted before step 6,** the fallback is the design's own
  rule: land the changes later, re-score, choose k again, and report both sets
  of numbers.
- **Revisit** change 2 if Audit decides wrong-target escalations should fail
  the task, and the fifth signal if calibration shows it firing on benign
  controls.
