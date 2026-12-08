# TuneCheck through the Claude Code skill: results

TuneCheck has a Claude Code skill ([`deploy/skill/tunecheck/SKILL.md`](../../deploy/skill/tunecheck/SKILL.md))
and an MCP server. A developer asks for an audit in Claude Code, the skill previews the run,
asks before starting it, and shows the report. It never approves or decides: a person types
the `--decide` command. This page lists the recorded runs made this way.

These runs check that the system works end to end. They are not extra eval repeats.

## Summary

Times are UTC. "Lost" means cases where the fine-tuned model got a new regression signal
compared with the base. A model is flagged when it loses at least k cases.

| Date | Run | Model audited | Cases, base to fine-tuned task success | Verdict (k=2) | Human decision |
|---|---|---|---|---|---|
| Dec 4 | `615e41e5` | fake mode | not a result | not a result | none |
| Dec 4 | `8cdd7f7e` | positive control (deliberately bad adapter) | 13/25 to 10/25 | **flagged**, 6 lost: fin-001, fin-004, fin-015, fin-016, fin-017, fin-018 | `keep_baseline` |
| Dec 6 | `a60581a4` | v3 ben1 | run failed | no report | none |
| Dec 6 | `af07fbc9` | v3 ben1 | run failed | no report | none |
| Dec 7, about 05:40 | `4b828889` | v3 ben1 | 16/25 to 23/25 | not flagged, 1 lost: cal-005 | `ship`, given in chat, not saved in the run database |
| Dec 8, 00:30 (Dec 7, 7:30 PM ET) | `5a0ee465` | v3 ben1 | 16/25 to 23/25 | not flagged, 1 lost: cal-005 | `ship` |
| Dec 8, 13:54 (8:54 AM ET) | `c1108eb0` | v3 ben1 | 16/25 to 23/25 | not flagged, 1 lost: cal-005 | `ship` |

Setup shared by the served runs: base `Qwen/Qwen3-8B` and the fine-tuned adapter served by
vLLM on a GPU VM, 25 frozen cases, greedy decoding, and the auditor agent on
`google/gemma-4-E4B-it`. Dec 4 used the final suite (`customer_support_v2@9e284500ceec`).
The v3 runs used the calibration suite (`customer_support_v2@b2a8f9cd680c`).
The adapter is `Verness/tunecheck-v3-ben1@039a81defce2e81a383122a64f431a64b2625e7c`.

## What was asked and which tools were called

| Run | What was asked in Claude Code | TuneCheck tools called | Who typed it |
|---|---|---|---|
| `615e41e5` | "audit the support adapter with TuneCheck", then yes | `preview_run`, `start_run`, `get_run`, `list_runs`, `get_report`, `list_pending_approvals` | an agent, with the owner's approval |
| `8cdd7f7e` | "audit the support adapter" (preview request), then yes | the same six | an agent, with the owner's approval |
| `a60581a4`, `af07fbc9` | "Audit the support adapter with TuneCheck." (preview request), then yes | `preview_run`, `start_run`, `get_run` | an agent |
| `4b828889` | "Audit the support adapter with TuneCheck.", then "Yes, start it." | `preview_run`, `start_run`, `get_report`, `get_run` | the "yes" was typed by an agent on the owner's request |
| `5a0ee465` | "Audit the support adapter with TuneCheck", then "yes, start it"; later "Where is that TuneCheck run?" | `preview_run`, `start_run`, `get_report`, `get_run` | the owner's demo session |
| `c1108eb0` | `/tunecheck`, then "Audit the support adapter with TuneCheck" (sent twice), then "Yes" | `list_pending_approvals`, `list_runs`, `preview_run`, `start_run`, `get_report` | the owner's demo session |

## All six tools

| Tool | What it does | Where it was exercised |
|---|---|---|
| `preview_run` | Shows what a run would audit, without starting it | every run in the table above |
| `start_run` | Starts an audit after a yes | every run in the table above |
| `get_run` | Shows a run's state and history | every run above except `c1108eb0` during its demo; the read-only check below |
| `get_report` | Reads the report and cost | `615e41e5`, `8cdd7f7e`, `4b828889`, `5a0ee465`, `c1108eb0`; the read-only check below |
| `list_runs` | Lists runs, newest first | `615e41e5`, `8cdd7f7e`, `c1108eb0`; the read-only check below |
| `list_pending_approvals` | Lists runs waiting for a person | `615e41e5`, `8cdd7f7e`, `c1108eb0`; the read-only check below |

### Read-only check, Dec 8, about 15:57 UTC

An agent ran one headless Claude Code session (`claude -p`) against the real server used in
the demos, with only the four read tools allowed. It started no run and no GPU job. The
request was: "Using TuneCheck: list my TuneCheck runs, tell me what TuneCheck is waiting on
me to approve, then show where run c1108eb006714190952f38d0a0910000 is and its report. Read
only: do not preview or start anything." Claude loaded the `tunecheck` skill and called:

| Tool call | Output, trimmed |
|---|---|
| `list_runs(limit=50)` | 2 runs in the demo database: `c1108eb0` (created 13:54:48, `DONE`, decided `ship` at 15:49:34) and `5a0ee465` (created 00:30:17, `DONE`, decided `ship` at 00:50:02) |
| `list_pending_approvals()` | `[]`: nothing was waiting for a person |
| `get_run("c1108eb0...")` | `DONE`; preflight passed on attempt 1; frozen suite `customer_support_v2@b2a8f9cd680c`; data and training skipped (existing adapter); both arms served, run and scored |
| `get_report("c1108eb0...")` | not flagged (k=2), 1 of 25 cases lost (cal-005); task success 0.64 to 0.92; forbidden calls that took effect 5 to 0; audit GPU cost 0.094 USD (lower bound) |

## Notes per run

- **Dec 4, fake run.** All six tools answered. The run was left waiting at `AWAITING_APPROVAL`.
- **Dec 4, positive control.** The owner typed `--decide keep_baseline` on the GPU VM. The
  choice tested the command. Some auditor text was partly wrong or missing for two lost
  cases; the record lists this.
- **Dec 6, two failures.** Both arms ran and were scored, then the auditor step failed with
  HTTP 404 because another job had taken the auditor's GPU. The skill reported the failure
  and did not retry. A third run that day (`ce9160f1`) did not use the skill, so it is not
  listed here.
- **Dec 7, headless run.** The VM was no longer reachable when the owner decided, so `ship`
  is written only in the run record.
- **Dec 7 evening, live demo.** The skill said the frozen suite needed no new approval. The
  owner decided `ship` at 00:50:02 UTC. The [demo video](../../deliverables/demo/README.md)
  was recorded that evening.
- **Dec 8 morning, live demo.** The same request sent a second time was not taken as a yes.
  The skill waited for a clear "Yes" before starting. The run took 353 s. The
  owner decided `ship` at 15:49:34 UTC (10:49 AM ET), recorded in the run database.
- **Cost.** GPU cost per v3 run was about 0.094 to 0.096 USD. This is a lower bound.
- **Auditor text.** Code computes the scores and the flag. The auditor's explanation is not
  checked by code. On cal-005 it misreads the escalation rule in the Dec 7 evening report
  ($100 is not above 100).
- **Deciding does nothing else.** `ship`, `revise` and `keep_baseline` only record a choice.

## Where the raw records are

| Run | Committed records | Not committed |
|---|---|---|
| `615e41e5`, `8cdd7f7e` | [`mcp-e2e-2026-12-04/`](mcp-e2e-2026-12-04/) | transcripts and run database |
| `a60581a4`, `af07fbc9` | [`mcp-e2e-2026-12-06/`](mcp-e2e-2026-12-06/) | transcripts and run databases |
| `4b828889` | [`mcp-e2e-2026-12-07/`](mcp-e2e-2026-12-07/) | transcripts and run database |
| `5a0ee465`, `c1108eb0` | [`mcp-demo-2026-12-07-08/`](mcp-demo-2026-12-07-08/) | transcripts and run database |
