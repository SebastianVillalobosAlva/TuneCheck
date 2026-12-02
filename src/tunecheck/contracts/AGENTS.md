# Contracts (shared by all sections)

The schemas every section builds against. **No single owner.** Changes need a pull request approved by every section that uses the changed schema.

## Rules

- Contracts are data definitions only: no business logic, no I/O, no model calls. One exception: `report.py` holds the metric table (`METRICS`) and the flag's signals (`case_signals`), because the Report's validators need them to check its rows and flag against the case records. Each table carries a version (`METRICS_VERSION`, `SIGNALS_VERSION`) that every report records; how k is chosen stays in `tunecheck.audit`.
- Every schema carries a version field. Breaking changes bump the version. `ScoreRecord` is at version 3 (it names its `arm`, `prompt_variant`, and `adapter_revision`, and counts `protected_field_changes` and `wrong_target_escalations`, decision 0007) and `Report` at version 2 (it checks each slot's record against them, the candidate slot's adapter included); version 1 files no longer load.
- Never change a contract to make one section's code pass. Raise it with the team instead.
- Every schema has a test that builds a valid example and rejects an invalid one.

## Schemas to define at kickoff

| Schema | Produced by | Used by |
|---|---|---|
| `RunConfig`: base model, workflow, data source, adapter or train, thinking mode, precision, decoding, server error ceiling | Platform | All |
| `RunState`: current state, transition history with timestamps and reasons | Platform | All |
| `WorkflowConfig`: task, typed tools, permissions, escalation rules, initial-state reference | Sandbox | Training (preflight), Audit |
| `Case` and `Suite`: starting state, task, expected outcome, scenario family, split, suite revision | Sandbox | Audit |
| `ActionRecord`: tool, arguments, attempted vs. executed, permission verdict, state change | Sandbox | Audit |
| `Episode`: model, case, full trace of messages and actions | Sandbox | Audit |
| `ScoreRecord`: per-episode scores computed by code | Sandbox | Audit, Platform |
| `ArtifactRef`: dataset revision, adapter hash, model ID, where it is stored | Training | All |
| `Report`: findings, each linked to episodes; versions of everything used | Audit | Platform |
| `HeldoutTemplates`: the ticket template of each held-out task ticket (decision record 0003) | Audit | Training |

Agree on field names together on day 1–2, then stub them here so every section can start.

## In plain words

A contract is an agreed data format: for example, what fields a `ScoreRecord` has. Each section writes code that produces or reads these objects, so if everyone builds against the same definitions, the pieces fit together even though four people build them separately. The section that produces a schema proposes it; every section that uses it approves changes.

## Progress

Tick each item in the pull request that finishes it. Dates assume week 1 is October 13–19 (see `docs/workplan.md`). **(you)** marks work only a person can do; **(team)** marks a team decision (see "Starting a session" in the root `AGENTS.md`).

**Week 1 (Oct 13–19)**
- [ ] **(team)** Field names for every schema in the table agreed by the whole team
- [ ] Every schema stubbed as a Pydantic model with a version field
- [ ] Each schema has a test that builds a valid example and rejects an invalid one

**Week 2 (Oct 20–26), integration milestone**
- [ ] The end-to-end run passes these objects between every section

## Done when

- Every schema in the table exists, is versioned, and is tested.
- No contract changed without approval from every section that uses it.
