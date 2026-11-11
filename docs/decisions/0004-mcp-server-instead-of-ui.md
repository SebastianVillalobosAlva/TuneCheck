# 0004. An MCP server in place of the web UI

Date: 2026-11-11
Status: proposed

Proposed by Training (`@verness`). The service and UI belong to Platform
(`@ishikagobin`), so Platform and the team decide. Nothing in this record is built.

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

## Consequences

- The MCP tools read and start runs; none of them changes a score, a suite, or a
  decision. The server code should have a test that lists its tools and fails if one
  of them can move a run out of `AWAITING_APPROVAL` or `NEEDS_REVIEW`.
- Tool docstrings become prompts the client model reads (root `AGENTS.md`), so they
  need the same care as agent prompts.
- Transport is open. Over stdio the server runs on the developer's machine and needs
  the run database there. On the service VM it needs MCP over HTTP plus some form of
  access control. Platform picks.
- Graders and interviewees need an MCP client to try the system. The demo video
  covers graders; the README would need setup steps for Claude Desktop or Claude Code.
- If the team accepts, Platform adds the `mcp` Python SDK with `uv add`, pinned, and
  rewrites the two UI items in `src/tunecheck/platform/AGENTS.md` and
  `docs/img/architecture.yaml`. The plan (`docs/tunecheck-project.md`) says "web
  service", so its owner should update that line too.
- Revisit if user interviews show developers will not install an MCP client.
