# PR 11 review validation, October 23, 2026 UTC

## Review result

The five blocking requests A1-A5 on `20844ce` are addressed. Two independent
pstack-style reviewers challenged the fixes and rechecked reproduced findings.
Their last targeted recheck at `458d0e9` found no remaining issue in those paths.
The branch includes main `f41c26a`, including Sandbox PR 13.

## What changed

- A1: HTTP 5xx and transport/request-timeout failures raise chained
  `ModelServerError`. A real-adapter suite test confirms an outage saves no
  model-error episode and can resume after recovery. HTTP 4xx, model-output
  failures and the episode elapsed deadline remain ordinary failures.
- A2: Truncation and budget overruns raise immediately. Raw payloads remain in
  the report; partial calls are not executed and diagnostic actions are not
  invented.
- A3: Unsupported or missing finish reasons fail. Empty tool-call completions,
  raw markup, legacy fields, JSON objects/lists and known call wrappers cannot
  become successful refusals. Bare tags mentioned in prose remain valid.
  The fresh review found legacy/list omissions and tag-boundary problems;
  regression tests cover all of them and adjacent legitimate replies.
- A4: Episodes use the canonical verified runtime. The pilot checks actual
  inference settings before requests and after the episode. Reports include
  workflow/seed hashes and source-byte identity plus Git/dirty state when
  available.
- A5: Tests pin adapter root/config/revision checks, both pilot cases' escalation
  targets, read ordering and actual smoke-library settings. One frozen recipe
  builds the training configs and metadata. The scripts generating the evidence
  below are committed and portable.

The pilot also rejects reads and writes batched before their results return,
repeated refund escalation, and unexpected adapter directory files. Failed model
loading or nonfinite training loss no longer reserves the output folder.

## Final checks

- Full suite: **634 passed, 2 skipped**.
- Training suite: **237 passed**, including 133 serving tests.
- Ruff lint and all 15 Training Python formatting checks pass.
- Scripted controls: **44 episodes**, **31 expected rejections**, **13 expected
  passes**, **zero false passes or false failures**. See `negative-controls.json`.
- Mutation checks: **36/36 deliberate faults detected** after a passing baseline.
  Each detection is a pytest test failure, not a setup or collection error.
  See `mutation-results.json` for selectors, source hashes and raw test output.

Regenerate from the repo with locked development dependencies:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check src/tunecheck/training tests/training
uv run python src/tunecheck/training/validation/run_controls.py
uv run python src/tunecheck/training/validation/run_mutations.py
```

These selected mutations establish that the named faults are caught. They are
not an exhaustive proof against every possible incorrect implementation.

## Scope and remaining work

These are CPU behavior checks using the real adapter, Sandbox and scorer, with
scripted HTTP responses and GPU snapshots. No fresh GPU run was performed; the
worker remains shelved. The historical October 21 live results predate these
rules and do not establish that the model passes this revised pilot.

The shared evaluation harness was rerun. Its two placeholder examples fail
because `run_one` is unimplemented; raw output is retained in
`template-harness.json` and marked blocked. Its numeric score is not a model
quality result. A checked training dataset and real candidate evaluation remain
follow-up deliverables. The PR is marked ready for teammate review.

Provenance verifies reported server settings and the local artifact, not GPU
execution. Context length, tokenizer revision and parser settings still require
integration into the shared parity contract. Keep both pilot arms on the same
immutable server. Shared runner usage/cleanup and a terminal reason on
`ModelTurn` remain Sandbox follow-ups; this PR uses the current public interface.
