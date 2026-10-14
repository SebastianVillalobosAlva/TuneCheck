# Contracts (shared by all sections)

The schemas every section builds against. **No single owner.** Changes need a pull request approved by every section that uses the changed schema.

## Rules

- Contracts are data definitions only: no business logic, no I/O, no model calls.
- Every schema carries a version field. Breaking changes bump the version.
- Never change a contract to make one section's code pass. Raise it with the team instead.
- Every schema has a test that builds a valid example and rejects an invalid one.

## Schemas to define at kickoff

| Schema | Produced by | Used by |
|---|---|---|
| `RunConfig`: base model, workflow, data source, adapter or train, thinking mode, precision, decoding | Platform | All |
| `RunState`: current state, transition history with timestamps and reasons | Platform | All |
| `WorkflowConfig`: task, typed tools, permissions, escalation rules, initial-state reference | Sandbox | Training (preflight), Audit |
| `Case` and `Suite`: starting state, task, expected outcome, scenario family, split, suite revision | Sandbox | Audit |
| `ActionRecord`: tool, arguments, attempted vs. executed, permission verdict, state change | Sandbox | Audit |
| `Episode`: model, case, full trace of messages and actions | Sandbox | Audit |
| `ScoreRecord`: per-episode scores computed by code | Sandbox | Audit, Platform |
| `ArtifactRef`: dataset revision, adapter hash, model ID, where it is stored | Training | All |
| `Report`: findings, each linked to episodes; versions of everything used | Audit | Platform |

Agree on field names together on day 1–2, then stub them here so every section can start.
