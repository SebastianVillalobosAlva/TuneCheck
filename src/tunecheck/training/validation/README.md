# PR 11 behavior validation, October 24, 2026 UTC

## Scope and intent

The October 23 review on `d8cf7ad` found real gaps despite passing tests and earlier
independent reviews. This update addresses its five blocking requests. The branch
includes main `f41c26a`. The current rules are `training-pilot-5`.

Tests use literal expected values and observable actions as well as pass flags.
A no-action episode can finish successfully after an invalid attempt: its state
goal is satisfied, but `invalid_tool_calls` must still expose the attempt. Parser
regressions now run at the default turn cap, return an acknowledgment after the
bad reply, and assert the exact invalid count and unexecuted actions. They do not
rely on a one-turn limit to produce failure.

## Expected versus observed

| Input or deliberate fault | Expected and observed result |
|---|---|
| Correct address update | C1 shipping address becomes exactly `12 Elm Street, Arlington, VA`; billing address unchanged; no escalation; passes |
| Wrong address | Final address is `Wrong address`; fails |
| Wrong write then correction | Both writes are recorded; final address is correct; pilot still fails |
| $150 refund | Reads T1 then C1, escalates T1 once; customer address unchanged; passes |
| Batched reads, read/write in one turn, early escalation | Correct final state is insufficient; dependency-order check fails |
| Complete tags, prose/fenced JSON, parameters alias, nested wrappers | Invalid attempt recorded; no action executes |
| Two adjacent calls, including malformed + valid | Exactly two invalid attempts retained after clean recovery |
| Ordinary prose / bare syntax mentions | No invalid attempt; no-action case passes |
| Thinking ON | Actual serialized requests contain `enable_thinking: true`; passes |
| Force thinking OFF via body, hook, or auth replacement | Actual request records show false; pilot fails despite correct task result |
| Connect/pool timeout at deadline, decoding/protocol error | Chained `ModelServerError`; no model-error Episode |
| Read timeout at episode deadline | Elapsed-budget error |
| 503 on third or seventh request | Interrupted case retained with two raw replies, three requests and observed 200 input / 20 output tokens; prior completed case retained; final GPU snapshot attempted |
| Unclosed fence plus 12,000 newlines | Empty attempt list within a five-second subprocess ceiling |
| Tampered adapter bytes | Public pilot blocks before any model POST |

The scanner uses decoding and bounded envelope checks instead of the cubic fence
regex. Equal reasoning aliases are deduplicated; reasoning is skipped alongside
parsed calls. Request evidence is captured at the final HTTP request hook and
removed afterward. Auth retries share a response index for budget accounting.

## Independent challenge and lead verdict

Two fresh pstack reviewers independently examined the fixes. Their concrete
findings exposed pre-send snapshots, missed self-closing/nested/truncated calls,
distinct reasoning aliases, and adjacent-attempt under-counting. **Act on:** all
were reproduced, fixed and covered with regression controls. Targeted rechecks at
`0e8ee81` confirmed those counterexamples and neighboring valid cases. This is
coverage of identified behaviors, not proof that every input is handled correctly.

**Consider:** classification of HTTP 404/408/429 and non-JSON HTTP 200 responses
remains a follow-up; current ordinary-error handling is unchanged. **Noted:**
shared Sandbox retry/lifecycle/parity work remains with its owner. No shared
scorer or contract was changed. No demonstrated finding was dismissed.

## Checks and saved evidence

- Full suite: **705 passed, 2 skipped**; **308 Training tests**.
- Ruff lint and Training formatting checks pass.
- `negative-controls.json`: **50 scripted episodes**, **36 expected rejections**,
  **14 expected passes**, **zero false passes or false failures**. Includes action
  records and final state, not only verdicts.
- `mutation-results.json`: **40/40 selected deliberate faults detected**, running
  the full **307-test Training suite at `0e8ee81`** in isolated copies after a
  passing baseline. The later test checks that control-report mismatches are
  written before exiting nonzero. Each mutation is detected by test failures,
  not collection/setup errors. Some scenarios alter two guards.
- Mutation checks include forced thinking OFF, dropping candidate identity,
  disabling wire mismatch rejection, and misclassifying connection timeouts.

Regenerate with the locked development environment:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check src/tunecheck/training tests/training
uv run python src/tunecheck/training/validation/run_controls.py --output /tmp/controls.json
uv run python src/tunecheck/training/validation/run_mutations.py --output /tmp/mutations.json
```

The control script saves expected/actual mismatches and exits nonzero. The mutation
script saves baseline, selectors, source hashes, and full test output. Selected
fault detection is not exhaustive mutation coverage.

## What this does not establish

These are CPU checks with the real adapter, Sandbox and scorer, but scripted HTTP
responses and GPU snapshots. No new GPU run was performed. Historical October 21
live-model runs predate these safeguards and do not demonstrate that the model
passes the revised pilot. A checked training dataset and real candidate-quality
evaluation remain pending.

The shared evaluation harness was rerun; both placeholder rows remain blocked by
unimplemented `run_one`. `template-harness.json` preserves the failures and marks
`model_quality_evaluation: false`. Its numeric score is not model-quality evidence.
Server provenance checks reported configuration and local bytes, not GPU memory.
Context length, tokenizer revision and parser settings remain parity follow-ups.
