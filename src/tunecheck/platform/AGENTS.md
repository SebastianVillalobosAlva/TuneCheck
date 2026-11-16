# Section 1: Platform

**Owner:** Ishika Gobin (`@ishikagobin`)
**Directories:** `src/tunecheck/platform/`, `src/tunecheck/main.py`, `deploy/`, `benchmarks/`, `tests/platform/`

## In plain words

Platform is the backbone. Every TuneCheck run is a request that moves through a fixed list of steps, called states (plan section 4 draws them). Your code defines those steps, saves every move to a small database, and calls the other sections' code at the right step. You also build the web page where a developer starts a run, approves a test suite, and reads the report, and you deploy the service to a server. You never write training, scoring, or report content yourself; you call the other sections through their public interfaces, and use their fakes until the real code exists.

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

## Progress

Tick each item in the pull request that finishes it. Dates assume week 1 is October 13–19 (see `docs/workplan.md`). **(you)** marks work only a person can do; **(team)** marks a team decision (see "Starting a session" in the root `AGENTS.md`).

**Week 1 (Oct 13–19)**
- [x] Sketch every state and legal transition from plan section 4 in LangGraph, each state wired to a stub
- [x] Persist each transition (state, timestamp, reason) to the run database
- [ ] **(you)** A basic service VM running (with Training, who confirms Jetstream2 access). An agent can help with the setup commands once you have access
- [x] Elapsed time and cost logged from the first run, so the early milestone has measurements

**Week 2 (Oct 20–26), integration milestone, due before course check-in 1 on Oct 27**
- [x] One request on workflow 1 goes through every state and produces a saved before/after report, using other sections' fakes where the real code is not ready

**Weeks 3–4 (Oct 27–Nov 9)**
- [x] Orchestrator failure handling: retry with a limit, propose a smaller supported model, or stop with a reason
- [ ] Request guardrail, with its refusal rate on harmful requests and false refusal rate on legitimate ones measured (built in #55; dev numbers only until a teammate writes held-out requests)
- [ ] Service and UI: start a run, watch its state, approve a suite, view a report, record the developer's decision
- [ ] Write the workflow 2 config once the **(team)** has picked workflows 2–5 (the Sandbox owner reviews it)

**Week 5 (Nov 10–16), due before course check-in 2 on Nov 17**
- [ ] Finish the service deployment on the VM (**(you)** for VM access)
- [x] Cost and latency reported for every comparison report, training cost separately (saved as `cost_and_latency.json` beside each report; setup and model-loading time not measured until real serving is wired in)
- [ ] UI shows reports and run history (weeks 5–6)

**Weeks 6–8 (Nov 17–Dec 7)**
- [ ] Benchmarks recorded in `benchmarks/README.md`: p50 and p95 latency, throughput, and cost per comparison report
- [ ] Deployment docs a stranger can follow
- [ ] **(you)** Demo video, and the Platform section of the paper (final submission Dec 5)

## Done when

- Every state in plan section 4 exists in code, an illegal transition raises an error, and a crashed run resumes from its last saved state.
- Every run ends in exactly one terminal state (`DONE`, `REJECTED`, `BLOCKED`, `FAILED`) with the reason saved.
- Tests cover each legal transition, an illegal one, and each terminal state.
- The guardrail reports both numbers. Refusing everything does not count as working.
- Benchmarks report numbers with n beside them, never a bare average (see `benchmarks/README.md`).
