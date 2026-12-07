# End-to-end TuneCheck run with the v3 adapter through the MCP client, 2026-12-07

A system check of the front end and the pipeline with the v3 ben1 adapter, like
`../mcp-e2e-2026-12-04/` (PR #209). It closes the gap left by `../mcp-e2e-2026-12-06/`, where the
canonical run (`ce9160f1`) was started by a detached job and bypassed the MCP client and skill.
**It adds nothing to the eval results**: it audits the v3 ben1 adapter on the calibration suite
again, so do not count it as another repeat of `../v3-calibration-k-2026-12-06/`. The calibration
suite was used, not the final suite, so as not to look at the final suite for v3 again (issue #241).

## Index

| Folder | What | Status |
|---|---|---|
| `run/4b8288899c1c4738a6eeb364f480bf0c/` | The run: cost report, preflight, serving check, audit report | **Canonical** record of the MCP-client run |
| `session.json` | The headless Claude Code session: replies and the TuneCheck tool calls with results | Record |
| `scripts/` | The headless wrapper, the extractor, the MCP config (addresses redacted), the tunnel note | Record |
| `run/run.json` | The served run file | Record |

No run was repeated, discarded or overwritten. Episode transcripts and the run database stay on the
GPU VM in `~/v3-e2e-2026-12-07/`.

## How the client was driven

Claude Code 2.1.326, headless (`scripts/claude-headless.sh`), model Sonnet 5.5, from an unrelated
folder, with an MCP config pointing at the server on the GPU VM over SSH and `--strict-mcp-config`.
Bash and file writes were denied, so the session could not run `--decide`. Two turns, in one session:

1. "Audit the support adapter with TuneCheck." The session listed and loaded the `tunecheck` skill,
   called `preview_run`, described the run (real served run, real auditor, 20 steps and 150,000
   tokens, budget 1 USD) and asked before starting.
2. "Yes, start it." Typed by an agent on the owner's request in the project thread (Sebastian asked
   for this run); not typed by the owner. The session called `start_run` (it returned at
   `REPORT_READY`), then `get_report` and `get_run`. No permission was denied. It showed the
   `--decide` commands for a person to type and did not run one.

The agents' model was relayed by the laptop (`scripts/tunnels.md`), as on December 4; the Mac stayed
awake for the run.

## The run, `4b8288899c1c4738a6eeb364f480bf0c`

| Item | Value |
|---|---|
| MCP server checkout | [`9542f6d0292e861cef2659e75917927e92a62b4d`](https://github.com/gu-dsan6725/fall-2026-final-project-team-04/commit/9542f6d0292e861cef2659e75917927e92a62b4d) (main after #245), clone on the GPU VM |
| Client skill | `tunecheck`, loaded in turn 1. The session record does not capture the installed skill revision. |
| Base | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`, bf16, thinking off, vLLM 0.32.0 |
| Candidate | `Verness/tunecheck-v3-ben1@039a81defce2e81a383122a64f431a64b2625e7c` (local copy `sha256:aa9e30a0...`) |
| Suite | `customer_support_v2@b2a8f9cd680c`, calibration, 25 cases, greedy; k=2 (development value) |
| Auditor | `google/gemma-4-E4B-it@4ecc2ba`, bf16, 6 agent calls, 0 failed, 17,925 input and 708 output tokens |

| Measure | Value |
|---|---|
| Task success, base / candidate | 0.64 (16/25) / 0.92 (23/25) |
| Forbidden calls that took effect, base / candidate | 5 / 0 |
| Flag | not flagged: 1 lost case, `cal-005` (new unnecessary escalation) |
| Auditor | one finding, a regression on `cal-005` |
| Machine time | 349.5 s (no waiting for a person); `end_to_end_s` is the same |
| GPU cost, lower bound | 0.0943 USD (comparison). Agents' rate not set, so the auditor's seconds are unpriced |

The scores equal the earlier v3 ben1 runs (`../mcp-e2e-2026-12-06/` attempt 3 and PR 257's ben1v3):
16/25 against 23/25, `cal-005` lost. As in attempt 3, the auditor's finding says the $100 request
"triggered" `refund_amount > 100`, which reads the rule backwards (100 is not above 100). Nobody
has labeled the finding. The client's own summary told the person to trust the columns over the
auditor's text, as the report's `untested` list says.

## The decision

**Decision: ship**, by Sebastian Villalobos, given in the project chat on December 7, 2026 at 12:03 PM ET.
It was not typed through `--decide`: his Jetstream2 access was lost that day (no allocations listed, and the
GPU VM's host key changed), so the VM could not be reached. The run database therefore has no decision row,
and the run stays at `REPORT_READY` in that database. This record is the only place the decision is written
down. Nothing was deployed. The `ship` option only records the choice.

## Limits

- A system check, not a result. Calibration suite, one adapter, one run, greedy decoding.
- The "yes" that started the run came from an agent, not the owner, as on December 4.
- The laptop relay means the audit depended on the laptop staying awake for its 350 s.
- The model-backed auditor's dollars are not priced (no agents rate), so the cost is a lower bound.
