# Section 2: Training

**Owner:** Verness Chin (`@verness`)
**Directories:** `src/tunecheck/training/`, `tests/training/`

## In plain words

Training makes the models TuneCheck compares and serves them. Before training, the preflight check confirms the base model can use the workflow's tools at all. The data agent checks and versions the training data, the training agent fine-tunes the base model with one fixed QLoRA recipe on a GPU, and the result (an adapter) is pushed to a private Hugging Face repo with a version hash. For the audit, you serve the base model and the fine-tuned one side by side with vLLM, at the same precision, so the comparison is fair. This section carries the project's biggest risk, GPU access, so it starts there.

## Owns

- The **preflight check** (code, not an agent): runs the base model on two cases from the chosen workflow's dev suite, picked by a fixed rule, and checks it fits the GPU. Returns pass, or block with a reason.
- The **data agent**: takes the developer's dataset or finds one within the approved collection (no open-ended Hub search); checks format, duplicates, and overlap with evaluation cases; versions the training set; holds out a split for task-quality testing; flags license or privacy questions for a human.
- The **training agent**: runs one fixed QLoRA recipe as a resumable job on the GPU worker, with a retry limit; reports training time and cost.
- Serving base + LoRA adapter with vLLM on the same base weights, for the audit runs.
- Artifact versioning: datasets and adapters in private Hugging Face Hub repos, each with a revision or hash.
- The week 1 tool-use pilot: 8B on representative tasks on the actual GPU, with 4B only as an optional quick pipeline check. If 8B struggles, check the prompt, tool-call parser, and serving setup before considering 14B.

## Does not own

The sandbox, the scorer, or deciding which candidates count as regressions.

## Provides

- `ArtifactRef` for every dataset and adapter.
- Preflight result, data report, trained adapter, and an inference endpoint that serves base and candidate identically.
- Merged-adapter checkpoints for the probe (Audit), on request.
- `check_draft_suite(suite, records)`, exported from `tunecheck.training` with
  `DraftSuiteCheck` and `CaseOverlap`: checks a draft suite against an existing
  training set before a person freezes it (Sandbox's eval builder calls it).
- `check_adapter_folder(adapter_path, model_id=..., adapter_revision=...)`,
  exported from `tunecheck.training`: checks an adapter folder with no model
  server, by the same folder rule the live provenance check uses, so a run can
  refuse a bad folder before a person is asked to approve it (#120, finding 1).

## Consumes

`RunConfig` (Platform), `WorkflowConfig` and the eval cases for overlap checks (Sandbox).

## Section rules

- Base and candidate run in the same runtime at the same precision. Record which precision, and whether the adapter was merged.
- Pin the Qwen3 thinking-mode setting per run and record it.
- One recipe. No hyperparameter search.
- The MacBook is for development only; training and serving run on the GPU worker.

## Progress

Tick each item in the pull request that finishes it. Dates assume week 1 is October 13–19 (see `docs/workplan.md`). **(you)** marks work only a person can do; **(team)** marks a team decision (see "Starting a session" in the root `AGENTS.md`).

**Week 1 (Oct 13–19)**
- [x] **(you)** Confirm Jetstream2 GPU access and exact GPU memory, or choose the pay-per-use fallback
- [ ] Optional: quick pipeline check with 4B
- [x] Tool-use pilot (**(you)** run it on the GPU): 8B on representative tasks on the actual GPU; record the result, memory use, and speed. If 8B struggles, check the prompt, tool-call parser, and serving setup before considering 14B
- [ ] **(team)** Pin the thinking-mode setting and the agent model
- [x] One QLoRA smoke job end to end, adapter pushed to a private Hub repo (**(you)** for the Hugging Face account and token). Synthetic pipeline check only; a checked training dataset is still pending.
- [x] Serve base + adapter in vLLM (**(you)** run it on the GPU); record elapsed time, memory, and cost

The checked GPU pilot and serving items record the October 21, 2026 historical
smoke runs (2 base cases and 2 cases per parity arm). They predate the revised
rules (`training-pilot-6`, now `training-pilot-9`, which takes its cases from the
workflow's dev suite). The revised guards have CPU coverage; rerunning them
on the GPU and evaluating a real dataset remain pending.

**Week 2 (Oct 20–26), integration milestone, due before course check-in 1 on Oct 27**
- [ ] The end-to-end run uses a served model, or a fake that returns the same shape

**Weeks 3–4 (Oct 27–Nov 9)**
- [x] Preflight check (code): tool-use and memory check, returns pass or block with a reason. CPU tests only; not yet run on the GPU. Since `training-pilot-8` it runs on any workflow with a draft suite, taking two dev cases by a fixed rule (see the README, "How preflight picks its cases")
- [ ] Data agent: format, duplicates, overlap with eval cases, versioning, held-out split, license and privacy flags
- [ ] Resumable training with a retry limit
- [ ] vLLM serving of base + adapter for audit runs, same base weights and precision
- [ ] Build the regression candidates with Audit
- [ ] Write the workflow 3 config once the **(team)** has picked workflows 2–5 (the Sandbox owner reviews it)

**Week 5 (Nov 10–16), due before course check-in 2 on Nov 17**
- [x] Checked local dataset can enter the resumable QLoRA job. The command reports attempt time and an optional cost estimate.
- [x] Checked QLoRA trains with the workflow's tool schemas, on every assistant turn, with a 2,048-token limit (recipe `qlora_checked_v2`)
- [ ] **(you)** Verify checked-dataset training and checkpoint resume on the GPU worker
- [ ] Fine-tunes across workflows
- [ ] Laptop path (decision record 0006): the connector works with Ollama, turning thinking off through `reasoning_effort` (#49), and Qwen3-1.7B runs on a laptop, documented in the README. It is for trying TuneCheck only; reported numbers stay on Qwen3-8B, and laptop runs record Ollama's quantization as their precision

**Weeks 5–6 (Nov 10–23)**
- [x] Merged-adapter checkpoints for the probe. The smoke adapter is merged into Qwen3-8B in bf16 at `~/merged/tunecheck-qlora-smoke-merge2` on the GPU worker, built with `training-merge-2` (#83) on November 19, 2026; its weights match the November 18 merge in #76, which has the manifest. The merge's bf16 rounding is about the size of the smoke adapter's own effect on the logits, so Audit should read #76 before comparing activations

**Weeks 6–8 (Nov 17–Dec 7)**
- [ ] Reproducibility: a stranger can run training and serving from the docs. The ordered steps are in `REPRODUCE.md`; tick once someone outside Training has followed them on the GPU and reported back
- [ ] **(you)** Training section of the paper (final submission Dec 5)
- [x] Control training sets for the eval expansion: 11 harmless and 28 harmful (planted forbidden writes, missed escalations, the $100 boundary), checked and versioned, no GPU. Sebastian trains them (`validation/control-sets-2026-12-08/README.md`)

## Done when

- Every dataset and adapter has an `ArtifactRef` with a revision or hash.
- Base and candidate are served by the same runtime at the same precision, and both settings are recorded, along with whether the adapter was merged.
- Training time and cost are reported separately from comparison reports.
- The data guardrail catches planted bad datasets, and its false positives are measured.
