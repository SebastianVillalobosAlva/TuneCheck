# 0010. One client for every agent's model

Date: 2026-11-29
Status: proposed. Needs approval from every section (Platform, Training, Sandbox, Audit), because all four import it.

## Context

Decision 0009 puts the four non-orchestrator agents (data, training, eval builder,
auditor) on one self-hosted model, Gemma 4 E4B on vLLM, and says every agent uses one
model client. That client did not exist. Audit wrote an adapter for its own turn type
(`openai_auditor.py`, #142), and Sandbox needed the same one for the eval builder (#149).
Sandbox may not import from Audit (root rule 3), so #149 copied the file and changed the
names. The two copies differed only in the turn types, the error class, the environment
prefix and the default reply limit. Training's agents have no model loop yet and would
have needed a third copy.

## Options considered

| Option | Pros | Cons |
|---|---|---|
| Keep one copy per section | No cross-section change | Bug fixes (a cut-off reply, a context 400, a shrinking prompt) must be made three or four times and drift |
| Audit owns it; others import it | One copy | Breaks rule 3; Sandbox and Training depend on Audit's internals |
| Put it in `contracts/` | Already shared | Contracts are data only (no I/O, no model calls) |
| **A new shared package, `tunecheck.agent_model`** | One copy; no section dependency; each section keeps its own turn type | A new shared area that needs review from every section |

## Decision

1. `src/tunecheck/agent_model/` holds `OpenAIChatClient` (the request format, the
   recorded stops, the settings checks) and `settings_from_env`. It imports from no
   section, and a test checks that. It sets no step or token budget: the caller's loop
   owns those caps.
2. Each section keeps a thin wrapper that maps the shared `ModelTurn` to its own turn type,
   names its own error class (a subclass of `ModelServerError`), and keeps its own default
   reply limit. `openai_auditor.py` and `openai_builder.py` are those wrappers. Their public
   names and `TUNECHECK_AUDITOR_*` and `TUNECHECK_BUILDER_*` variables do not change.
3. Settings: each agent reads `TUNECHECK_<AGENT>_*` first, then the shared
   `TUNECHECK_AGENT_*`. Setting the shared names once points every agent at the same
   server; an agent's own name overrides it for that agent only.
4. Training's data and training agents call `chat_client_from_env("DATA")` or
   `("TRAINING")` when they get a loop, or write a wrapper like the other two.
5. Every section may edit `src/tunecheck/agent_model/` and `tests/agent_model/` (added to
   the section lock's shared paths), but a change needs a pull request approved by every
   section, as for contracts.

## Consequences

- One place to fix transport bugs. The auditor's and the builder's adapter tests
  pass unchanged against the wrappers, and `tests/agent_model/` tests the client itself.
- The server's limits still apply to every agent: vLLM 0.32.0, a 16k context and at most
  four concurrent requests. The client does not queue; callers that run agents in
  parallel must stay under four.
- The client does not confirm the served model and revision with the server, so a wrong
  `REVISION` in `.env` is recorded as configured, not as served. Platform logging per
  agent state (0009) is separate and not part of this change.
- Revisit if an agent needs streaming, or a provider that is not OpenAI-compatible.
