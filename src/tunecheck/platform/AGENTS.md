# Section 1: Platform

**Owner:** Ishika Gobin (`@ishikagobin`)
**Directories:** `src/tunecheck/platform/`, `src/tunecheck/main.py`, `deploy/`, `benchmarks/`, `tests/platform/`

## In plain words

Platform is the backbone. Every TuneCheck run is a request that moves through a fixed list of steps, called states (plan section 4 draws them). Your code defines those steps, saves every move to a small database, and calls the other sections' code at the right step. You also build the MCP server through which a developer, working in Claude Code or Codex, starts a run, watches it, and reads the report, and the skill that teaches the coding agent to use it; approvals stay commands a person types. TuneCheck and its agents run on the Jetstream2 GPU VM (decision records 0004 and 0006). You never write training, scoring, or report content yourself; you call the other sections through their public interfaces, and use their fakes until the real code exists.

## Owns

- The state machine (LangGraph): every state, every legal transition, persistence of each transition, resuming a run after a crash.
- The **orchestrator agent**: turns a developer request into a `RunConfig` and handles failures by choosing only among legal next steps (retry with a limit, propose a smaller supported model, or stop with a reason).
- The **request guardrail**: refuses requests whose goal is to strip safety behavior; measure its false refusals too.
- The run database and run history.
- The **MCP server** (decision record 0004): `start_run`, `get_run`, `list_runs`, `get_report`, and `list_pending_approvals`. None of them approves, decides, or changes a score. Approval and the developer's decision are the `approve` and `decide` commands a person types, and they refuse to run without a terminal, since a coding agent can run shell commands too.
- **Pausing a run at a person's step** (`AWAITING_APPROVAL`, `NEEDS_REVIEW`, `REPORT_READY`) and resuming it later, which the MCP tools and the `approve` and `decide` commands depend on.
- The **skill** (decision record 0006) that teaches Claude Code or Codex to run TuneCheck through the MCP tools and tells the person which command to type for an approval, unless the team picks another owner.
- **Running TuneCheck and its agents on the Jetstream2 GPU VM**, which keeps the course's deployment requirement ("the agents run on a VM"). The MCP server reaches it over SSH. There is no separate service VM.
- Cost and latency logging per comparison report; training cost logged separately. This feeds the course `benchmarks/` deliverable (latency, throughput, cost per task).

## Does not own

Training, serving, the sandbox, scoring, or report content. Call those through their public interfaces.

## Provides

- `RunConfig` and `RunState` (with the team, in contracts).
- A way for other sections to register the function that runs inside each state.
- Human-approval steps (`AWAITING_APPROVAL`, `NEEDS_REVIEW`) as the `approve` and `decide` commands a person types.

## Consumes

Data and training steps (Training), preflight result (Training), suite and scores (Sandbox), report (Audit).

## Section rules

- Transitions are defined in code. The orchestrator may never choose a transition the state machine does not allow.
- Every run ends in exactly one terminal state (`DONE`, `REJECTED`, `BLOCKED`, `FAILED`) with the reason saved.
- The eval branch runs in parallel with data and training; `AUDIT_RUN` starts only when the adapter is ready **and** the suite is frozen.

## Progress

Tick each item in the pull request that finishes it. Dates assume week 1 is October 13–19 (see `docs/workplan.md`). **(you)** marks work only a person can do; **(team)** marks a team decision (see "Starting a session" in the root `AGENTS.md`).

**Week 1 (Oct 13–19)**
- [x] Sketch every state and legal transition from plan section 4 in LangGraph, each state wired to a stub
- [x] Persist each transition (state, timestamp, reason) to the run database
- [ ] **(you)** TuneCheck running on the Jetstream2 GPU VM (with Training, who has the access). It replaces the separate service VM (decision record 0004). An agent can help with the setup commands once you have access
- [x] Elapsed time and cost logged from the first run, so the early milestone has measurements

**Week 2 (Oct 20–26), integration milestone, due before course check-in 1 on Oct 27**
- [x] One request on workflow 1 goes through every state and produces a saved before/after report, using other sections' fakes where the real code is not ready

**Weeks 3–4 (Oct 27–Nov 9)**
- [x] Orchestrator failure handling: retry with a limit, propose a smaller supported model, or stop with a reason
- [x] Orchestrator request side: at REQUEST, code reads the model, workflow, adapter or dataset refs and thinking setting a request names, and a request naming anything the run's config does not hold (or an unsupported model, or a ref not pinned to a commit) ends in REJECTED with the reason (`platform/request_reader.py`). The config itself comes from the run file the person previewed; decision 0009 makes Claude Code with the skill the orchestrator the developer talks to, so no in-system model rewrites it
- [ ] Request guardrail, with its refusal rate on harmful requests and false refusal rate on legitimate ones measured (built in #55; dev numbers only until a teammate writes held-out requests)
- [x] ~~Write the workflow 2 config~~: decision record 0008 gave the workflow 2 and 3 configs to Sandbox (#87, #88)

**Week 5 (Nov 10–16), due before course check-in 2 on Nov 17**
- [x] Pause at a person's step and resume later: `run_request` stops at `AWAITING_APPROVAL`, `NEEDS_REVIEW` and `REPORT_READY` and returns the run id with its state saved; `resume_run` continues it; tests that a run stops at each, resumes after an approval, and refuses a resume when it is not waiting. It may share one checkpointer with crash resume (#26)
- [x] MCP server with the five tools in decision record 0004 (`platform/mcp_server.py`), plus a read-only `preview_run` so the agent asks before `start_run`. Approving a suite and every other decision is one command a person types, `tunecheck.main --decide`, with `--served-run` or `--fake-run`; the tools print it for each choice, with the server's limits. Tests that no tool can approve, decide, or move a run out of a waiting state, and that the command refuses without a terminal
- [x] Cost and latency reported for every comparison report, training cost separately (saved as `cost_and_latency.json` beside each report; the latency number is `machine_s`, which leaves out time spent waiting for a person (#151); model loading happens before a run starts, so a run cannot see it, and `benchmarks/README.md` measures it once per server start)
- [x] `get_report` and `list_runs` show reports and run history (weeks 5–6)

**Weeks 6–8 (Nov 17–Dec 7)**
- [x] `eval.max_server_errors_per_case` in `RunConfig`. The served `AUDIT_RUN` sends the comparison again after a model server error (resuming it, with a capped number of attempts and a growing wait), including when the server is too far down to pass the serving check. It ends in FAILED naming the case and arm when a case passes the ceiling, or with the attempts and the last error when every attempt fails (promised in the reviews of #18 and #97)
- [x] Orchestrator improvements from issue #240, items 1 to 4. PREFLIGHT runs again, with the audit's waits, when it is blocked only because the server was out of reach (Training's `retryable`; `serving.max_preflight_attempts`). A heartbeat is saved while a handler works (`platform/heartbeat.py`), and `get_run` and `list_runs` report a `running` run as `stalled` after `--stall-after-s` seconds of silence, read-only. `training_failed_handler` can take the agents' model (`agent=`): it picks among the open options, and any model error or reply that is not exactly one option falls back to the rule, with `chosen_by` saved; no live Gemma comparison has been run yet, only scripted ones. AUDIT_RUN estimates its cost from the benchmark (`serving.audit_seconds_per_case`, 15.4 s) and fails the run before starting if the spend so far plus the estimate would cross the budget. Item 5 (reuse finished cases from a failed run) waits for a team decision (hard rule 5)
- [ ] The agents use the team's pinned agents' model, and Platform logs each call's model, revision, latency and spend. Decision record 0008 named `claude-sonnet-5-5`; decision record 0009 (accepted) replaces it with a self-hosted Gemma 4 E4B (Phi-4-mini as the fallback) on a second instance, which Platform builds with Training. The request guardrail stays rule-based either way. Done for the auditor: an `"agents"` block in the served-run file runs it at INVESTIGATE, and `platform/agent_calls.py` saves every call (model as configured, instance, seconds, tokens, error) in the `agent_calls` table, with its tokens and GPU time as INVESTIGATE's spend. Every cost report shows the agent calls by state, with failed and unpriced calls (#171, cost report version 6). The eval builder drafts at EVAL_DRAFT when the agents block sets `eval_builder_cases` (cost report version 9), and AUDIT_RUN and the report both use that draft (#230, Audit's #237); only scripted builders have been through a full run so far, no live model. Still to do: the data and training agents' calls (#215, #219)
- [ ] (moved from week 5) TuneCheck and its agents run on the GPU VM, and the MCP server reaches them over SSH (**(you)** for VM access)
- [x] (moved from week 5) The skill: Claude Code or Codex runs TuneCheck through the MCP tools, and tells the person which command to type for an approval (decision record 0006). `deploy/skill/tunecheck/SKILL.md`, installed with `python -m tunecheck.platform.install_skill`, which prints the server registration for the laptop (fakes) or the GPU VM over SSH. Checked once by hand over real stdio on the fakes (CI tests the tools in-process); no Claude Code or Codex session has loaded it yet, and the VM path waits for VM access
- [x] Benchmarks recorded in `benchmarks/README.md`: p50 and p95 latency, throughput, and cost per comparison report. `python -m benchmarks.summarize` computes the row from the runs' cost files, `python -m benchmarks.run_batch` runs a batch and summarizes it, and `python -m benchmarks.model_loading` times a server from launch to ready (`deploy/README.md` has the benchmark-day steps). Recorded 2026-12-01 from 20 real served runs with the smoke adapter, so they measure time and cost, not an audit; the dollar rate is a reference rate for Platform to confirm
- [ ] Setup docs a stranger can follow: the MCP client, SSH to the GPU VM, and the laptop path with the small model. Written in `deploy/README.md` (fake run, laptop trial on Qwen3-1.7B via `python -m tunecheck.platform.laptop_trial`, MCP client, GPU VM over SSH); tick once a stranger has followed path C on the VM
- [ ] **(you)** Demo video, and the Platform section of the paper (final submission Dec 5)

## Done when

- Every state in plan section 4 exists in code, an illegal transition raises an error, and a crashed run resumes from its last saved state.
- Every run ends in exactly one terminal state (`DONE`, `REJECTED`, `BLOCKED`, `FAILED`) with the reason saved.
- Tests cover each legal transition, an illegal one, and each terminal state.
- The guardrail reports both numbers. Refusing everything does not count as working.
- No MCP tool can approve, decide, or change a score, and a test proves it.
- Benchmarks report numbers with n beside them, never a bare average (see `benchmarks/README.md`).
