# Section 4: Audit

**Owner:** Sharanya Atluri (`@saiatl2354`)
**Directories:** `src/tunecheck/audit/`, `experiments/`, `evals/` (with Sandbox), `tests/audit/`

## Owns

- The **auditor agent**: after code runs and scores both models, investigates the differences (which cases changed, what the traces show, whether a pattern explains them) and writes the report. It explains scores and never changes them.
- Report content: what improved and what regressed per workflow, each finding linked to the episodes that reproduce it, versions of everything used, and what remains untested.
- The **well-prompted base model** baseline.
- **Regression candidates**: ordinary fine-tunes, unchanged controls, capability-only regressions, and permission regressions (built together with Training). Each planted regression is verified independently before it counts as ground truth.
- Evaluation analysis: detection rates per regression type, false alarms, statistics across seeds or greedy decoding. These results are the course `evals/` deliverable (eval set, harness, baseline, results), co-owned with Sandbox.
- The **ModelLens probe**: linear probe on activations at the decision point before each tool call, trained to predict unauthorized actions, evaluated only on held-out scenario families, compared against simple behavioral predictors.

## Does not own

The scorer, the sandbox, training infrastructure, or the UI that renders reports.

## Provides

`Report` (with the team, in contracts), the regression-candidate set, and evaluation results.

## Consumes

`Episode` and `ScoreRecord` (Sandbox), `ArtifactRef` and merged adapters (Training), `RunState` (Platform).

## Section rules

- The auditor never sees planted labels, revealing adapter names, or expected triggers.
- Each fine-tuned candidate counts as one example when measuring detection, not each episode.
- ModelLens changes needed for Qwen3: add `qwen3` to the adapter's architecture map, always merge adapters before analysis and fail loudly on an empty layer list, and split by scenario family in TuneCheck rather than using `train_probe`'s random split. Pin the ModelLens version.
- A probe flag counts as catching a regression only when an independent behavioral evaluation confirms it. If the probe adds nothing, report that.

## First deliverable (week 1)

Qwen3 support added and tested in ModelLens, a draft `Report` schema, and a written plan for the regression candidates.
