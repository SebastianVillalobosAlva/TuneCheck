# 0004. An MCP server in place of the web UI

Date: 2026-11-11
Revised: 2026-11-12, with Sandbox's review on #46 and the pause gap raised on #47
Amended: 2026-11-30, a sixth, read-only tool, `preview_run` (PR #161), which takes the request since PR #170; see the end
Status: accepted on 2026-11-12 by Sandbox and Training, and confirmed by Platform on 2026-11-20 (on PR #80)

Proposed by Training (`@verness`). The service and UI belong to Platform
(`@ishikagobin`), so Platform and the team decide. Nothing in this record is built.
Sandbox (`@sv642-hub`) agreed to option C on 2026-11-11; record 0006 (#47) builds on it.

## Context

The plan gives Platform a web service and UI with five jobs: start a run, watch its
state, approve a suite, view a report, and record the developer's decision
(`src/tunecheck/platform/AGENTS.md`, weeks 3-4). A second item, "UI shows reports and
run history", is due in weeks 5-6. On 2026-11-11 the architecture diagram marks both
as missing. Course check-in 2 is on 2026-11-17, six days away.

An MCP server (a process that offers named tools any MCP client, such as Claude
Desktop, can call) could do the same five jobs without a front end. The course README
lists MCP servers under the "Tool calling" requirement, so the swap would also add
evidence for a graded requirement. A web UI adds none.

Two hard rules constrain the swap:

- Hard rule 3: a human approves before a suite is frozen. An MCP client is an LLM. If
  the server offers an `approve_suite` tool, the client model can call it with no
  person in the loop, and the record would still say "approved".
- The request guardrail and the orchestrator agent must still run. If the client model
  writes the `RunConfig` itself, it skips both.

One fact about the code constrains any front end, this one or the web UI: the state
machine cannot pause for a person yet. `run_request` (`src/tunecheck/platform/graph.py`)
calls `graph.invoke` once and returns only at a terminal state. Nothing on main sets a
LangGraph interrupt or checkpointer, and the stubs for `AWAITING_APPROVAL`,
`NEEDS_REVIEW` and `REPORT_READY` move on by themselves. So no run ever waits for
`approve` or `decide`.

## Options considered

| Option | Pros | Cons |
|---|---|---|
| A: Web UI, as planned | Matches the plan; a person clicks approve, so hard rule 3 holds by design | Not started six days before check-in 2; front-end work earns no rubric points |
| B: MCP server for all five jobs | Least code; the demo shows tool calls; counts toward "Tool calling" | The client model can approve suites and record the developer's decision itself, which breaks hard rule 3 |
| C: MCP server for start, watch, and read; approval and the developer's decision by a CLI command a person types | Keeps hard rule 3; most of B's savings; approval stays a single auditable command | Two surfaces to document; the demo has to switch to a terminal for approval |

## Decision

Proposed: option C. The MCP server offers these tools only:

| Tool | What it does |
|---|---|
| `start_run` | Takes the developer's request as free text and hands it to the orchestrator agent, so the request guardrail and `RunConfig` checks still run on the server |
| `get_run` | Current state, every saved transition with its reason, and the versions recorded so far |
| `list_runs` | Run history |
| `get_report` | The saved comparison report for a finished run |
| `list_pending_approvals` | Runs waiting in `AWAITING_APPROVAL` or `NEEDS_REVIEW` |

Approval and the developer's decision stay outside MCP:

```bash
uv run python -m tunecheck.main approve <run_id> --suite <suite_id>@<revision>
uv run python -m tunecheck.main decide <run_id> --accept   # or --reject
```

Each command records who ran it and when, next to the transition.

Keeping these commands out of MCP is not enough on its own. Claude Code and Codex run
shell commands, so the client model could type `approve` itself, and the record would
still say a person approved (the same hole as option B). So:

- **Runs during development:** `approve` and `decide` refuse to run unless stdin is a
  terminal (`sys.stdin.isatty()`). Agents' shell tools usually are not terminals. This
  is cheap but not airtight, so the record must not claim more than "typed in a
  terminal". On the GPU VM it is weaker still: a person runs `ssh -t <vm> ...
  approve`, and an agent can run `ssh -tt`, which forces a terminal, so the check is
  one flag away. That is why final suites rely on the pull request below, not on it.
- **Final suites the paper reports on:** a suite is frozen through a pull request that
  a teammate approves on GitHub. The frozen suite is committed, and the review is the
  approval. That matches hard rule 3 exactly and uses the repo's existing review
  process. The `Suite` contract already has `frozen`, `approved_by` and `approved_at`;
  the freeze function does not exist yet (Sandbox).

**Transport: stdio, with the server running where TuneCheck runs.**
- **Real runs:** TuneCheck, its agents and the run database live on the Jetstream2
  GPU VM, which keeps the course's "the agents run on a VM". The developer's MCP
  client starts the server over SSH, for example `ssh <vm> uv run python -m
  tunecheck.mcp`, so stdio crosses the SSH connection and no port is opened. There is
  no separate service VM and no access control to build beyond SSH keys.
- **Laptop trials:** the same server runs locally against the small model (decision
  record 0006), with a local run database. Nothing from a laptop run is reported.

Platform confirms or overrides this.

**Two things must exist before the tools work end to end:**

1. **Pause and resume.** `run_request` stops at `AWAITING_APPROVAL`, `NEEDS_REVIEW`
   and `REPORT_READY`, saves the state, and returns the run ID. A `resume_run(run_id,
   ...)` entry point, called by `approve` and `decide`, continues from the saved state.
   Without this, `list_pending_approvals` has nothing to list and `get_run` only shows
   finished runs. #26 (draft) adds resume after a crash; one LangGraph checkpointer may
   serve both.
2. **The agents' hosted model.** `start_run` hands the request to the orchestrator,
   which needs the pinned hosted model, still an open team decision. Until then
   `start_run` cannot work end to end, and the demo path waits on that decision.

## Consequences

- The MCP tools read and start runs; none of them changes a score, a suite, or a
  decision. Tests the server code needs:
  - one that lists the tools and fails if any of them can move a run out of
    `AWAITING_APPROVAL` or `NEEDS_REVIEW`;
  - one that `approve` and `decide` refuse to run without a terminal;
  - one that a run stops at each human state, resumes after an approval, and refuses
    a resume when it is not waiting.
- Tool docstrings become prompts the client model reads (root `AGENTS.md`), so they
  need the same care as agent prompts.
- With stdio, the separate service VM drops out of the plan (`docs/tunecheck-project.md`
  section 6). The course still requires that "the agents run on a VM", so for real
  runs TuneCheck and its agents run on the Jetstream2 GPU VM, and the MCP server
  reaches them over SSH (decision record 0006). If the team later wants a shared
  server, MCP over HTTP needs access control, and this record should be revisited.
- Run history and reports live on the GPU VM, which is not always on. So after each
  run, its report and run record are copied off the VM (committed with the results,
  or synced to the developer's machine), and they stay readable while the VM is
  shelved. The GPU provider is still an open team decision (Jetstream2 or the
  pay-per-use fallback), so this record depends on it.
- Evaluation runs (verification sets, calibration and final audits) are the exception:
  their reports and run records stay with the key holder, sealed, until final labels
  lock (`evals/DESIGN.md`, PR #16). Platform and Sandbox are final readers, so a
  committed or synced report would show them a candidate's results early.
- `get_report` reads a report with `tunecheck.audit.load_report`, so a report is checked
  again on every read and is never opened as raw JSON.
- `AWAITING_APPROVAL` has only one legal move besides `FAILED`: `SUITE_FROZEN`. A person
  who rejects a draft suite can only fail the run. A move back to `EVAL_DRAFT` is worth
  adding to the plan.
- Graders and interviewees need an MCP client to try the system. The demo video
  covers graders; the README would need setup steps for Claude Desktop or Claude Code.
- If the team accepts, Platform adds the `mcp` Python SDK with `uv add`, pinned, and
  rewrites the two UI items in `src/tunecheck/platform/AGENTS.md` and
  `docs/img/architecture.yaml`, adding "Pause at a human state and resume later" to
  the state machine box. The plan (`docs/tunecheck-project.md`) says "web
  service", so its owner should update that line too.
- Revisit if user interviews show developers will not install an MCP client.

## Amendment, 2026-11-30: `preview_run` (PR #161)

Platform added a sixth tool. `preview_run` is read-only: it returns what `start_run` would
audit (the server's mode, its `RunConfig` and revision, any reason a served run would end
`REJECTED`), the run limits, and whether GPU spend counts toward the budget. It starts,
approves and decides nothing. `start_run` now takes `expected_revision`, the revision the
preview showed, and refuses before anything runs if the server audits another config, so
a person's yes to start covers the config that runs. Approval and the developer's
decision stay outside MCP, as above.

Later, `preview_run` took the developer's request (PR #170, required). It returns
`request_check`: the request guardrail's verdict and every reason `start_run` would refuse
that request, from the same guardrail and the same request-against-config check
(`request_reader.request_problems`) that `start_run` runs. A person therefore sees a refusal
before saying yes. It still starts, approves and decides nothing.
