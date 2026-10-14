# Section 3: Sandbox

**Owner:** Sebastian Villalobos (`@sv642-hub`)
**Directories:** `src/tunecheck/sandbox/`, `workflows/`, `suites/`, `evals/` (with Audit), `tests/sandbox/`

## Owns

- The **sandbox engine**: typed actions, a simulated environment with state, and a permission oracle. One engine for every workflow.
- **Workflow configs** in `workflows/` (one YAML file and seed state per workflow). Reviews every workflow config, including the ones teammates write.
- The **scorer** (code, not an agent): task success, tool-call validity, permission violations (attempted and executed), state changes, escalations.
- The **eval builder agent**: drafts test cases from a workflow config. Code computes each expected outcome from the permission rules and environment; the LLM never decides the correct answer.
- Suite freezing: human approval, then a versioned, frozen suite in `suites/`.
- Running episodes: given a model endpoint and a frozen suite, produce `Episode` and `ScoreRecord` objects.
- Co-owns the course `evals/` folder with Audit: the harness scores TuneCheck with this section's scorer.

## Does not own

Training, serving, report writing, or interpreting what score differences mean.

## Provides

`WorkflowConfig`, `Case`, `Suite`, `ActionRecord`, `Episode`, `ScoreRecord`, and a function that runs a model on a frozen suite.

## Consumes

A model endpoint (Training), `RunConfig` (Platform).

## Section rules

- Adding a workflow must not require new engine code. If it does, fix the engine.
- The scorer and permission oracle get unit tests before anything depends on them.
- No real side effects: every tool acts on the simulated environment only.
- Final held-out cases are split by scenario family and hand-verified.
- Track how often the eval builder's drafts are accepted without changes.

## First deliverable (week 1)

Workflow 1 runs in the engine with a fake model, and the scorer has tests.
