# Section 2: Training

**Owner:** Verness Chin (`@verness`)
**Directories:** `src/tunecheck/training/`, `tests/training/`

## Owns

- The **preflight check** (code, not an agent): runs the base model on a small fixed set of tool-use cases for the chosen workflow, and checks it fits the GPU. Returns pass, or block with a reason.
- The **data agent**: takes the developer's dataset or finds one within the approved collection (no open-ended Hub search); checks format, duplicates, and overlap with evaluation cases; versions the training set; holds out a split for task-quality testing; flags license or privacy questions for a human.
- The **training agent**: runs one fixed QLoRA recipe as a resumable job on the GPU worker, with a retry limit; reports training time and cost.
- Serving base + LoRA adapter with vLLM on the same base weights, for the audit runs.
- Artifact versioning: datasets and adapters in private Hugging Face Hub repos, each with a revision or hash.
- The week 1 tool-use pilot: 4B → 8B → 14B, stop at the first that passes.

## Does not own

The sandbox, the scorer, or deciding which candidates count as regressions.

## Provides

- `ArtifactRef` for every dataset and adapter.
- Preflight result, data report, trained adapter, and an inference endpoint that serves base and candidate identically.
- Merged-adapter checkpoints for the probe (Audit), on request.

## Consumes

`RunConfig` (Platform), `WorkflowConfig` and the eval cases for overlap checks (Sandbox).

## Section rules

- Base and candidate run in the same runtime at the same precision. Record which precision, and whether the adapter was merged.
- Pin the Qwen3 thinking-mode setting per run and record it.
- One recipe. No hyperparameter search.
- The MacBook is for development only; training and serving run on the GPU worker.

## First deliverable (week 1)

GPU access confirmed, pilot result recorded, and one QLoRA adapter trained end to end and pushed to the Hub.
