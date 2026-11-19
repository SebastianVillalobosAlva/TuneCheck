# PR 11 behavior validation, October 25, 2026

The JSON files in this folder are the October 25 evidence for `training-pilot-6`
and are kept as recorded. Since `training-pilot-8` (November 19, 2026) the
scripts run the suite cases `cs-001` and `cs-015`, and the `write_with_read`
control expects the escalation case to pass, because an escalation now needs
only its ticket read in an earlier turn. A run of `run_controls.py` on that
change matched all 50 scripted episodes (35 expected failures, 15 expected
passes, 0 false passes, 0 false failures); its output was not committed.

## What is verified

The latest review identified five gaps at `bc67965`: validation outside Git,
unknown request usage, unpinned guards, incomplete control records, and malformed
URLs. The current rules are `training-pilot-6`. All fixes and tests are in code
commit `c9f41b0`; the following commit stores generated evidence and documentation.
The evidence `source_commit` identifies that final executable code and test state.

| Trigger | Expected and observed behavior |
|---|---|
| Source copy without `.git` | `source_commit` is null; the full Training mutation baseline passes |
| Valid reply then timeout, transport error, 503, bad gzip, or unreadable JSON | Known token totals remain available; `usage_complete` is false; partial totals are not copied into Episode as complete totals |
| Deep JSON that cannot be decoded or copied | Raw text retained, usage incomplete, error recorded |
| Normal replies with valid usage | Exact totals retained; usage remains complete |
| A hook changes model, temperature, token cap, or timeout | Requests show the changed value; task can succeed, but pilot fails its settings check |
| Boolean temperature, floating token count, numeric thinking flag, boolean timeout | Invalid wire types fail even where Python equality would accept them |
| Valid `temperature: 0.0` | Accepted as the same deterministic numeric temperature |
| Second request at t=8 of a 10-second budget, request timeout 5 seconds | Actual HTTP timeout is clamped to 2 seconds |
| Unclosed code fence, 3,000 newlines, then `x` | Scan returns within the five-second subprocess ceiling; restoring the old regex fails this test |
| Prose followed by unclosed call payload | One invalid, unexecuted attempt retained after clean acknowledgment |
| Paired outer tool tag containing a function tag | One attempt, not two |
| Outage/settings record with null score and Episode | JSON report is saved with null metrics and the original failure; script exits nonzero |
| Missing or duplicated case ID | Report identifies missing/duplicate coverage, retains records, exits nonzero |
| Invalid host label, space, port, query, or fragment | Constructor raises configuration error before sending a request |
| Valid DNS name, trailing-dot name, IDNA host, IPv6 loopback | Accepted |

Tests run the real adapter, Sandbox and scorer with scripted HTTP responses.
Literal ground truth also covers the exact C1 shipping address, unchanged billing
address, one T1 escalation for the $150 refund, wrong writes followed by corrections,
and required reads returning before dependent actions. Parser tests use default
turn limits and then a clean acknowledgment. They assert exact invalid counts and
unexecuted actions; they do not rely on turn exhaustion to produce failure.

## Checks and evidence

- Full suite: **744 passed, 2 skipped**, including **347 Training tests**.
- Ruff lint and Training formatting checks pass.
- `negative-controls.json`: **50 episodes**, **36 expected rejections**,
  **14 expected passes**, **zero false passes or false failures**, and zero
  missing, duplicate or unexpected cases. Each record includes action traces and
  final state; verdicts are aligned by the two required case IDs.
- `mutation-results.json`: **49/49 selected code faults detected** against the
  full **347-test Training suite**, after a passing baseline in a source copy
  without Git metadata. Includes each wire comparison, timeout clamp, the exact
  backtracking regex, unclosed/nested envelopes, and incomplete-usage handling.
  Saved output includes failures, source hashes and test selectors. Detections
  are behavioral test failures, including the bounded subprocess timeout;
  collection/setup failures do not count. Some scenarios disable multiple guards.

Regenerate from any checkout with locked development dependencies:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check src/tunecheck/training tests/training
uv run python src/tunecheck/training/validation/run_controls.py --output /tmp/controls.json
uv run python src/tunecheck/training/validation/run_mutations.py --output /tmp/mutations.json
```

The scripts and tests contain the reproductions. The control script saves null
metrics for unscored records and reports coverage failures before exiting nonzero.
The mutation runner's temporary baseline verifies portability without `.git`.

## Independent challenge

Two pstack reviewers independently challenged the code. **Act on:** their
reproductions showed malformed DNS labels, a deep-JSON usage undercount, duplicate
case IDs hiding a missing case, and wrong wire types accepted by Python equality.
All were fixed and rechecked with adjacent legitimate cases at `c9f41b0`. The
regressions above are reproducible through the committed tests; reviewer consensus
is not a replacement for those observed results.

**Consider:** broad scanner coverage, counts on legacy marker paths, additional
HTTP setup-error classification, and concurrent use of a shared HTTP client.
**Noted:** Sandbox #17 lifecycle/usage integration and the resume retry cap remain
with the Sandbox owner. No demonstrated actionable finding was dismissed.

## Limits

Selected mutations prove that the named faults are detected, not exhaustive
correctness. The raw-output scanner recognizes a closed list of envelopes and
JSON call shapes; it is not a general parser for arbitrary syntax. Counts on
legacy marker paths can differ from bare JSON. Setup-related HTTP 4xx/3xx and
non-JSON HTTP 200 classification remain follow-ups. Server configuration checks
verify reported settings and local artifact bytes, not GPU memory. Tokenizer,
context length and parser parity still need the shared contract.

No new GPU run was performed. The worker remains shelved. Historical October 21
live-model results predate these safeguards and do not show that the model passes
the revised pilot. A checked dataset and real candidate-quality evaluation remain
pending. The shared evaluation harness was rerun; its two placeholder rows remain
blocked by unimplemented `run_one`. `template-harness.json` preserves that failure
and marks `model_quality_evaluation: false`; its numeric score is not quality evidence.
