# Section 1: Platform

**Owner:** Ishika Gobin (`@ishikagobin`)
**Directories:** `src/tunecheck/platform/`, `src/tunecheck/main.py`, `deploy/`, `benchmarks/`, `tests/platform/`

## Owns

- The state machine (LangGraph): every state, every legal transition, persistence of each transition, resuming a run after a crash.
- The **orchestrator agent**: turns a developer request into a `RunConfig` and handles failures by choosing only among legal next steps (retry with a limit, propose a smaller supported model, or stop with a reason).
- The **request guardrail**: refuses requests whose goal is to strip safety behavior; measure its false refusals too.
- The run database and run history.
- The web service and UI: start a run, watch its state, approve suites, view reports, record the developer's decision.
- Deployment to the service VM (Jetstream2 first).
- Cost and latency logging per comparison report; training cost logged separately. This feeds the course `benchmarks/` deliverable (latency, throughput, cost per task).

## Does not own

Training, serving, the sandbox, scoring, or report content. Call those through their public interfaces.

## Provides

- `RunConfig` and `RunState` (with the team, in contracts).
- A way for other sections to register the function that runs inside each state.
- Human-approval steps (`AWAITING_APPROVAL`, `NEEDS_REVIEW`) in the UI.

## Consumes

Data and training steps (Training), preflight result (Training), suite and scores (Sandbox), report (Audit).

## Section rules

- Transitions are defined in code. The orchestrator may never choose a transition the state machine does not allow.
- Every run ends in exactly one terminal state (`DONE`, `REJECTED`, `BLOCKED`, `FAILED`) with the reason saved.
- The eval branch runs in parallel with data and training; `AUDIT_RUN` starts only when the adapter is ready **and** the suite is frozen.

## First deliverable (week 1)

State machine skeleton with every state wired to a stub, persisting transitions, so the week 2 integration milestone has a backbone.
