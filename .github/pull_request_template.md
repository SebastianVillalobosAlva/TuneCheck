## What this changes

<!-- One or two sentences. -->

## Section

- [ ] Platform
- [ ] Training
- [ ] Sandbox
- [ ] Audit
- [ ] Repo-wide setup

## Checklist

- [ ] `uv run pytest` passes
- [ ] `uv run ruff check .` is clean
- [ ] Docs updated if behaviour changed (`docs/architecture.md`, a decision record)
- [ ] If this changes the system's output, you re-ran the evals and committed the results
- [ ] Stays inside my section (other sections' changes are described in an issue instead)
- [ ] Touches `src/tunecheck/contracts/`: every section that uses the changed schema has approved, and the schema version is bumped if the change is breaking
- [ ] New dependencies added with `uv add` and pinned
- [ ] No secrets, model weights, or run outputs committed
- [ ] Changes a score, verdict (including a guard's pass or block), contract, or reported number: ran `/pstack:interrogate` and fixed every "act on" item (or explained why not below). Otherwise: said below why it was skipped

## Reviewer

<!-- Tag a teammate. Every pull request gets reviewed by someone who did not write it. -->
