# PR 11 review validation — 2026-10-22

## Verdict

All reproduced blocking review findings are fixed. Two independent pstack-style reviewers found no remaining substantive defects after the corrections. Their review covered code through `76886ff`; the subsequent `d60450c` only supplies explicit escalation facts required by latest main.

## Checks

- PR branch: 256 passed, 1 skipped. Training tests: 99 passed.
- Integration with main `7ba22fb`: 295 passed, 1 skipped in an isolated merge checkout.
- Ruff lint passes on both trees; all 12 Training Python files pass formatting. Repository-wide formatting identifies three pre-existing files in the shared `evals/` directory, outside this PR's ownership.
- Scripted negative controls: 36 episodes, 25 expected rejections and 11 expected passes; zero false passes and zero false failures. See `negative-controls.json` for expected and observed outcomes.
- Mutation checks: all 11 deliberately introduced code faults were detected by behavioral tests. See `mutation-results.json`.

The checks exercise malformed and unknown calls, forbidden actions, incorrect read order, wrong intermediate writes followed by correction, wrong-ticket escalation, failed reads, incorrect answers, missing actions, and nonfinite response data. Adjacent valid controls include extra successful reads and repeating the exact requested update. Tests use the real adapter, Sandbox and scorer with scripted HTTP responses and GPU snapshots.

## Corrections

Malformed/truncated responses retain evidence and fail truthfully. The pilot rejects invalid, unauthorized, failed, premature and incorrect intermediate actions. It verifies reported model/runtime/precision and adapter configuration plus weight hashes, assigns unique IDs, refuses report overwrites, checkpoints every case, preserves late failures, records limits and bounded HTTP diagnostics, and exits unsuccessfully on failure. Smoke timing separates load, training and export.

## Limits and pending dependencies

These are CPU behavior checks, not a fresh GPU run or evidence of model improvement. The GPU worker remains shelved. Historical live smoke results predate these stricter checks. Server provenance checks reported configuration and artifact bytes, not GPU execution attestation.

The shared evaluation harness was run and its raw results retained in `template-harness.json`. Both placeholder examples fail because `run_one` is unimplemented. Its numeric score is not a model quality result; the real dataset/evaluation remains pending.

The comment proposing `ModelServerError` depends on Sandbox PR 13, which was not merged into the tested main revision. The Training README records this integration dependency. PR 11 remains draft pending the real training dataset.
