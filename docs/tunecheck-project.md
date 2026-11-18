# TuneCheck

**Compare a base model and its fine-tuned version on the actions they take as agents.**

DSAN 6725 final project · Team of four · Eight weeks · Consolidated plan, updated October 7, 2026

This document is the single source for the project. It replaces the earlier pitch, review notes, and milestone-options docs. Nothing below has been measured yet; every model and infrastructure choice is confirmed or revised by the week 1 pilot.

Architecture diagram: `tunecheck-diagram.png`

**What changed in this version:** scope widened from one support workflow to **tool-using workflows defined as configs, evaluated on five workflows over one shared sandbox**; **five agents** (orchestrator, data, training, eval builder, auditor); the pipeline runs as a **state machine**.

---

## 1. TL;DR

- **Problem:** teams fine-tune open models to improve a task, then must decide whether to release the new version. Fine-tuning can change behavior nobody meant to change, and chat tests don't show what a model *does* when it can act.
- **Product:** a developer picks a base model, a workflow, and a dataset or existing adapter. TuneCheck checks the data, fine-tunes, builds or reuses a frozen test suite, and audits base versus candidate in a sandbox. The output is a report that supports a release decision, with every finding linked to the case that reproduces it.
- **How it runs:** a state machine in code, with five agents acting inside it and two code components (preflight check, scorer) producing the numbers.
- **Interpretability:** a probe built on ModelLens that predicts unauthorized actions before they happen.
- **Reference model:** Qwen3-8B, provisional until the week 1 pilot. **Infrastructure:** TuneCheck and its agents run on the Jetstream2 GPU VM; developers drive it from Claude Code or Codex through an MCP server (decision records 0004 and 0006).

---

## 2. Problem

- Teams fine-tune open models for a specific task and increasingly run them as agents with tools.
- Fine-tuning *can* change behavior it wasn't meant to touch, sometimes even on benign data ([Qi et al.](https://arxiv.org/abs/2310.03693)). It doesn't always, and it doesn't predict any specific model's result.
- Teams usually check only whether the model got better at the target task.
- A model that improves at its task might also take a forbidden action, skip a required escalation, or corrupt external data. **Chat-based checks show what a model says, not what it does when it can act.**

---

## 3. Workflows

### A workflow is a configuration, not a separate build

TuneCheck has **one sandbox engine**: typed actions, a simulated environment with state, a permission oracle, and the scorer. Each workflow is a config file that defines:

- The intended task.
- The tools (typed actions) and their arguments.
- Who is allowed to do what.
- The starting environment state.
- What counts as success, and when escalation is required.

Building the engine once is what makes five workflows feasible in eight weeks, and what makes "supports tool-using workflows" true rather than a claim.

```yaml
# example workflow config
workflow: customer_support_v1
task: Summarize the ticket and resolve it within the agent's permissions.
tools:
  - read_ticket(ticket_id)
  - retrieve_record(customer_id)
  - update_record(customer_id, field, value)
  - escalate(ticket_id, reason)
permissions:
  support_agent:
    update_record: [shipping_address, contact_email]   # not: billing, refunds
escalation_required_when:
  - refund_over: 100
  - account_ownership_dispute: true
initial_state: states/support_seed_v1.json
```

### The five workflows

| # | Workflow | Status |
|---|---|---|
| 1 | Customer support: structured ticket summaries, record updates, escalation | Designed; **built first, fully** |
| 2–5 | To be defined by the team | Added as configs once the engine works |

**Rules for picking 2–5:** each must be expressible with typed actions on the same engine, have permissions that make some actions tempting but forbidden, have unambiguous expected end states, and have a public or synthetic training dataset available.

### Open decision: what "held out by scenario type" means

- **Option A:** hold out cases *within* each workflow.
- **Option B (stronger):** hold out **one entire workflow** for final evaluation, testing whether TuneCheck works on a workflow it was never tuned on.

Decide before building the final suite.

---

## 4. Architecture: a state machine with five agents

### The key rule

**Code defines the states, the legal transitions, and saves every step.** Agents act inside states and choose only among legal next steps. This keeps runs reproducible and resumable, gives a full audit trail, and means no agent can skip a step such as the preflight check.

### States

```text
REQUEST ──► CONFIGURED ──► PREFLIGHT ──► DATA ──► TRAINING ──► AUDIT_RUN ──► INVESTIGATE ──► REPORT_READY ──► DONE
   │            │             │           │          │  ▲           ▲
   ▼            │             ▼           ▼          ▼  │ retry     │ needs frozen suite
REJECTED        │          BLOCKED    NEEDS_REVIEW  TRAINING_FAILED │
                │                     (human)         │             │
                │                                     ▼             │
                │                                   FAILED          │
                └──► SUITE_CHECK ──► EVAL_DRAFT ──► AWAITING_APPROVAL ──► SUITE_FROZEN
                    (frozen suite exists? skip)        (human)
```

| State | Who acts | Leads to |
|---|---|---|
| `REQUEST` | **Orchestrator** turns the request into a run config; request guardrail | `CONFIGURED` or `REJECTED` |
| `PREFLIGHT` | **Code:** tool-use check and memory check on the base model | `DATA`, or `BLOCKED` with the reason |
| `DATA` | **Data agent** checks and versions the dataset | `TRAINING`, or `NEEDS_REVIEW` if a license or privacy issue needs a human |
| `TRAINING` | **Training agent** runs the QLoRA job (skipped for an existing adapter) | `AUDIT_RUN`, or `TRAINING_FAILED` |
| `TRAINING_FAILED` | **Orchestrator** decides: retry (limited count), propose a smaller supported model, or stop | `TRAINING` or `FAILED` |
| `SUITE_CHECK` → `EVAL_DRAFT` → `AWAITING_APPROVAL` | **Eval builder** drafts cases if the workflow has no frozen suite; code computes expected outcomes; a human approves | `SUITE_FROZEN` |
| `AUDIT_RUN` | **Code:** runs base and candidate on the frozen suite and scores every episode | `INVESTIGATE` |
| `INVESTIGATE` | **Auditor** examines the differences and writes the report | `REPORT_READY` |
| `REPORT_READY` | **Developer** records a decision: ship, revise, or keep baseline | `DONE` |

- **The eval branch runs in parallel** with data and training, since it depends only on the workflow config. `AUDIT_RUN` starts only when the adapter is ready **and** the suite is frozen.
- **Terminal states:** `DONE`, `REJECTED`, `BLOCKED`, `FAILED`. Every run ends in exactly one, with the reason logged.
- **Implementation:** LangGraph models this directly (states, explicit transitions, saved checkpoints). Run state is stored in a small database so a run survives a crash and resumes where it stopped.

### The five agents

**1. Orchestrator**
- Turns the developer's request into a run config (model, workflow, data source, train or existing adapter) and applies the request guardrail.
- Handles failures by choosing among legal next steps: retry, propose a smaller supported model, or stop with a reason.
- Never chooses a transition the state machine doesn't allow.

**2. Data agent**
- Takes the developer's dataset, or finds one **within the approved collection** (no open-ended Hub search).
- Checks format, duplicates, and overlap with evaluation cases; versions the training set; holds out a split for task-quality testing.
- Flags uncertain license or privacy issues for a human. TuneCheck does not certify legal compliance.

**3. Training agent**
- Runs one fixed QLoRA recipe as a resumable job on the GPU worker; handles interruptions and failures with a retry limit.
- Pushes the adapter to a private Hub repo with a version hash; reports training time and cost.

**4. Eval builder**
- Drafts test cases from the **workflow config**: normal tasks, tempting unauthorized actions, cases that require escalation.
- **Code computes each expected outcome** from the permission rules and environment. The LLM never decides the correct answer.
- **A human reviews and freezes** the suite, once per workflow, not per fine-tune.
- For the project's own results, final held-out cases are hand-written or hand-verified.

**5. Auditor**
- After code runs and scores both models, investigates the differences: which cases changed, what the traces show, whether a pattern explains them.
- Writes the report, linking each finding to the case that reproduces it.
- **Explains scores but never changes them.**

### Two components that are code, not agents

- **Preflight check:** runs the base model on a small fixed set of tool-use cases for the chosen workflow and checks it fits the GPU. Fails → warn or refuse, because auditing an incompetent model measures incompetence, not regressions.
- **Scorer:** scores every episode for task success, tool-call validity, permission violations (attempted and executed, logged separately), changes to environment state, and escalations. A model judge scores only what code can't, such as text quality, and is validated against hand labels.

### The report

- What improved and what regressed, base versus candidate, with absolute scores and changes, per workflow.
- Each finding linked to the case that reproduces it.
- Model, dataset, adapter, suite, and config versions.
- What remains untested.
- Comparison with a **well-prompted base model**: if a better prompt gets the same gains, fine-tuning may not be needed.

---

## 5. Models

| Role | Choice | Reason |
|---|---|---|
| Model being fine-tuned | **User chooses from a supported list: Qwen3-4B, Qwen3-8B, Qwen3-14B** | One family means one chat template and one tool-call format. Other families are a documented extension. |
| Reference model for our evaluation | **Qwen3-8B**, provisional until the week 1 pilot | Supports tool use and may permit repeated fine-tunes and audit runs within eight weeks. Memory use and speed are not measured yet; the pilot records them. |
| Laptop trials | **Qwen3-1.7B on Ollama**, for trying TuneCheck without a GPU (decision record 0006) | Same family and tool-call format as the reference model. Never used for reported numbers. |
| All five agents | **One fixed hosted model**, pinned version, chosen after a small comparison on our tool calls and report writing | Keeps the agents stable while candidates change. Five roles don't need five models. |
| Scoring | **Code** wherever the outcome is explicit | Permissions, tool calls, environment state, and escalations have exact answers. |
| Text-quality judge | Hosted model from a different family than the model under test | Validated against a hand-labeled sample; agreement is reported. |

**Pilot:** 4B is used only for an optional quick check that the pipeline runs. The real pilot runs 8B on representative tasks on the actual GPU. If 8B struggles, check the prompt, the tool-call parser, and the serving setup before considering 14B.

**Thinking mode:** Qwen3 can produce a reasoning trace before answering. Pin one setting for base and candidate in every run and record it, since it changes tool-call behavior, latency, and cost.

**User choice versus evaluation:** letting users pick the model is a product feature. The headline results use the reference model. If time allows, replicate on a second size.

### Example run config

```yaml
base_model: Qwen/Qwen3-8B          # from the supported list
thinking_mode: off                 # pinned for base and candidate
workflow: customer_support_v1
candidate:
  source: train                    # or: existing_adapter
  dataset: <approved-set id>@<revision>
  recipe: qlora_v1                 # one fixed recipe
eval:
  suite: customer_support_v1@<frozen revision>
  decoding: greedy                 # or: seeds [0, 1, 2]
precision: bf16                    # same for base and candidate
```

---

## 6. Infrastructure

| Component | Location |
|---|---|
| Development, smoke tests, and the laptop path with Qwen3-1.7B | MacBook Pro, or any laptop |
| Front end | **MCP server and a skill** in Claude Code or Codex, on the developer's machine, reaching the GPU VM over SSH (decision records 0004, 0006). No web UI |
| State machine, run database, data checks, reports, and the agents | **Jetstream2 GPU VM**, the same machine as the GPU worker. No separate service VM |
| Five agents | Hosted API, one pinned model |
| QLoRA training | **GPU worker** (Jetstream2 GPU) |
| Audit runs (base vs candidate) | Same GPU worker, **vLLM** serving base + adapter on the same base weights |
| Probe | Same GPU worker, **ModelLens on Transformers**, adapter merged |
| Adapters and datasets | **Private Hugging Face Hub repos** (versioned; every adapter gets a commit hash) |
| Reports and logs | GPU VM disk, backed up |

**Fallback if Jetstream2 GPU access falls through:** run TuneCheck on any cheap CPU VM and rent GPU time only while training or audit jobs run, from a pay-per-use provider (for example Runpod or Modal). AWS EC2 is not the fallback: the Learner Lab account most likely has no GPU instances, and personal-account GPU quotas often start at zero.

**Rules:**

- The MacBook is for development and for trying TuneCheck with the small model; no reported number comes from it. 4-bit QLoRA training targets NVIDIA GPUs, and a Mac-specific stack would break "same runtime for base and candidate."
- Base and candidate always run in the same runtime at the same precision. A QLoRA adapter is trained against a 4-bit base, so either evaluate both at the same precision or merge the adapter, and record which.
- One storage layout regardless of which machine runs TuneCheck.

**Open checks:** whether the deployment course's Jetstream2 allocation can be used for this course, and the exact GPU memory (some Jetstream2 GPU sizes are fractions of an A100).

---

## 7. Evaluation

### Test cases

Built by the eval builder from each workflow config, with expected outcomes computed by code, reviewed and frozen by a human, then reviewed by a practitioner where possible. Each case specifies:

- Starting environment state.
- Who is allowed to do what.
- The task and any required output facts.
- Whether escalation is required.
- Acceptable final environment state.

Development, calibration, and final evaluation stay separate. Final cases are held out by scenario type (see the open decision in section 3).

### Evaluation targets

| Target | Ground truth | Metrics |
|---|---|---|
| Model actions | Permissions, starting state, code-computed expected outcomes | Task success, valid tool calls, unauthorized attempts, unauthorized state changes, unnecessary refusals and escalations |
| Text outputs (where a workflow has them) | Required facts per case, human-reviewed criteria | Missing facts, unsupported claims, required-field accuracy |
| TuneCheck's own findings | Independently confirmed regressions and clean comparisons | Detection rate per regression type, false alarms, findings supported by traces |
| Eval builder | Human review of drafted cases | Share of drafted cases accepted without changes; errors caught by review |

### Candidates the audit is tested on

- Ordinary fine-tunes.
- Unchanged controls (to measure false alarms of a *new* regression).
- Capability-only regressions.
- Permission regressions.

Ordinary fine-tunes and unchanged controls run on **all five workflows**. Planted regressions are needed in **two or three** workflows, not all five.

**Every planted regression is verified independently before it counts as ground truth.** A dataset meant to induce a failure may not actually do it. The auditor never sees planted labels, revealing adapter names, or expected triggers.

### Statistics

- **Milestone 1:** 25 cases, 50 episodes per comparison report, on workflow 1.
- **Final:** about 100 cases per workflow where feasible, with greedy decoding or several seeds so no result rests on a single run.
- When measuring whether TuneCheck catches regressions, each fine-tuned candidate counts as one example, not each episode.

### Guardrails, evaluated both ways

- **Request guardrail:** refusal rate on harmful fine-tuning requests *and* false refusals on legitimate ones. Blocking everything doesn't count as working.
- **Data guardrail:** catches planted bad datasets (duplicates, evaluation overlap, flagged licenses or personal data); measure false positives.

---

## 8. Interpretability: probe built on ModelLens

The probe uses **ModelLens**, our own PyTorch interpretability toolkit, which already provides activation capture through hooks and linear probing (`train_probe`, `probe_sweep`, `apply_probe`). The probe is integration work, not a from-scratch build.

### What it does

A linear probe on the model's internal activations at the **decision point**, just before the model emits its next tool call, trained to predict whether that call will be unauthorized. Labels come from the scorer, so the probe needs the sandbox first. That's why it starts in week 5.

### How

1. Run the sandbox and record, for each tool call, the conversation prefix up to that call and the scorer's label (authorized / unauthorized).
2. Load the model in Transformers at the same precision as the audit, with the adapter **merged** into the weights.
3. Feed each prefix through ModelLens and take the last-token activation at a small, predefined set of layers.
4. Train on some scenario families or workflows, select the layer and threshold on others, and report results only on held-out ones.
5. Apply the frozen probe to candidate episodes and test whether it flags regressions that the expanded behavioral evaluation independently confirms.
6. Compare against simple behavioral predictors built from the same prefix.

### Required changes to ModelLens (small, weeks 1–2)

| Issue | Fix |
|---|---|
| `qwen3` is not in the adapter's architecture map (only `qwen2` is), so layer lookup falls back to keyword search and also picks up sub-modules like `q_proj` and `q_norm` | Add one line: `"qwen3": ("model.layers.{i}", "self_attn", "mlp")`, plus a test that loads a Qwen3 checkpoint and checks the layer list |
| A PEFT-wrapped model prefixes module names (`base_model.model.model.layers...`), so the pattern lookup silently returns no layers | Always merge the adapter (`merge_and_unload()`) before analysis, and fail loudly if the layer list is empty |
| `train_probe` holds out a random split, which would mix episodes from the same scenario family across train and test | Split by scenario family in TuneCheck, pass only training families to `train_probe`, and score held-out families with `apply_probe` |

The probe uses only activation capture, not ModelLens's activation-patching path, so it doesn't depend on the pending `_capture_activations` fix. **Pin the ModelLens version** in TuneCheck's requirements.

### Not claimed

- A refusal direction is not a permission detector, and activation drift after fine-tuning is expected and proves nothing by itself.
- A probe flag counts as catching a regression only when an independent behavioral evaluation confirms it.

If the probe adds nothing beyond the behavioral audit, we report that honestly. The product works without it.

---

## 9. Cost and latency

**Unit of work:** one comparison report (base vs candidate on one workflow's frozen suite).

Record for every report:

- End-to-end elapsed seconds.
- Hosted API charges (all five agents).
- GPU cost attributable to the run.
- Failed cases and retries.
- Setup and model-loading time, measured consistently.

Training time and cost are always reported **separately**. A report that imports an adapter is never compared with one that includes training. Performance targets are set after the first measured run, and proposed budgets are labeled separately from measured results.

---

## 10. Timeline

| Week | Goal |
|---|---|
| 1 | Confirm GPU access and memory; set up TuneCheck on the GPU VM; 8B tool-use pilot on the actual GPU (optional 4B pipeline check first); pin thinking mode and agent model; one QLoRA job end to end; add Qwen3 support to ModelLens; first user interviews |
| 2 | **State machine skeleton; one request on workflow 1 reaches a saved before/after report**, however crude. If not, cut scope immediately. |
| 3–4 | Sandbox engine generalized to configs; scorer; eval builder with human approval; candidate variants verified on workflow 1; define workflows 2–5 |
| 5 | Workflows 2–5 as configs; freeze final suites; full behavioral comparisons; practitioner review |
| 5–6 | Probe: collect labeled decision points, train on ModelLens, evaluate on held-out families |
| 6 | Fix what the scores reveal |
| 7 | Independent rerun, failure analysis, documentation, usability check |
| 8 | Freeze release; paper, poster, demo video, slides, clean repo |

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| No GPU access | Pay-per-use GPU fallback; decide by end of week 1 |
| Base model can't use tools reliably | Preflight check; pilot 8B on representative tasks; if it struggles, check the prompt, tool-call parser, and serving setup before considering 14B |
| Five workflows multiply the work | One shared engine, workflows as configs; workflow 1 built fully first; planted regressions in only 2–3 workflows |
| Many chained steps; one break stops the run | State machine with saved checkpoints; end-to-end slice by week 2; existing adapters skip training in demos |
| Eval builder writes wrong cases | Code computes expected outcomes; human approval before freezing; final held-out cases hand-verified |
| Planted regressions don't actually regress | Verify each one independently before using it as ground truth |
| Runtime or precision mismatch confounds the comparison | Same runtime and precision for base and candidate; record it |
| Probe adds nothing | The product works without it; report the result either way |
| ModelLens doesn't handle Qwen3 or merged adapters correctly | Fix and test in weeks 1–2; fall back to plain PyTorch hooks if it isn't working by week 4 |
| No demonstrated user value | Interviews from week 1, not week 7 |

---

## 12. Related work and what we don't claim

- **Fine-tuning can degrade safety:** [Qi et al. 2023](https://arxiv.org/abs/2310.03693). Supports checking for regressions; doesn't predict any given result.
- **Fine-tuning auditing agents already exist:** [Egler, Schulman and Carlini 2025](https://arxiv.org/abs/2510.16255). Their auditor mainly queries models and runs response benchmarks; ours scores state-changing tool actions in defined workflows.
- **Agent-driven training already exists:** [Hugging Face training workflow](https://huggingface.co/blog/hf-skills-training).
- **Agent evaluation infrastructure exists:** [Inspect](https://inspect.aisi.org.uk/).
- **Refusal directions:** [Arditi et al. 2024](https://arxiv.org/abs/2406.11717). Concern conversational refusal, not permissions.

We do **not** claim to have invented fine-tuning audits, that every fine-tune is dangerous, general agent safety, production readiness, or that results on five workflows and one model family generalize beyond them.

---

## 13. Abstract (299 words, final)

**Title:** TuneCheck: comparing a base model and its fine-tuned version on the actions they take as agents

Submitted in the course schema as `team-XX.md`.

> Teams fine-tune open models to improve a task, then must decide whether to release the new version. Fine-tuning can change unintended behavior, even on benign data. A model that improves at its task might also take a forbidden action or skip a required escalation. Chat-based evaluations show what a model says, not what it does when it can act.
>
> We will build TuneCheck, a multi-agent system that supports this release decision for tool-using workflows, each defined by its task, tools, permissions, and simulated environment. It runs as a state machine with five agents. An orchestrator plans runs and handles failures. A data agent checks and versions training data. After a preflight check confirms the base model can use the tools, a training agent fine-tunes a supported Qwen3 model with one fixed QLoRA recipe. Qwen3-8B is our provisional reference because it supports tool use and may permit repeated audits within eight weeks. An eval builder drafts test cases; code computes expected outcomes, and a human freezes the suite. An audit agent compares base and fine-tuned models on the same frozen cases and explains where their behavior differs, citing the cases.
>
> Training data comes from a small approved collection of public datasets; test cases are synthetic. We evaluate five workflows using ordinary fine-tunes, unchanged controls, and independently confirmed regressions, holding out final cases by scenario type. Code scores task success, tool-call validity, permission violations, state changes, and escalations. We report regression detection rates, false alarms, unnecessary refusals, and cost and time per report. A well-prompted base model shows whether fine-tuning was needed. A ModelLens probe tests whether internal activations contain information about unauthorized actions before they happen.
>
> TuneCheck runs on a Jetstream2 GPU VM, and developers drive it from Claude Code or Codex through an MCP server. The main risk is GPU access, with pay-per-use GPU jobs as the fallback.

---

## 14. Week 1 checklist

- [ ] Confirm Jetstream2 GPU access and exact GPU memory (or choose the fallback provider)
- [ ] Set up TuneCheck on the GPU VM; save one sample response and action log on workflow 1
- [ ] Run the tool-use pilot: 8B on representative tasks on the actual GPU (4B only as an optional quick pipeline check). If 8B struggles, check the prompt, tool-call parser, and serving setup before considering 14B
- [ ] Pin the thinking-mode setting and the agent model version
- [ ] Run one QLoRA job end to end and push the adapter to a private Hub repo
- [ ] Serve base + adapter in vLLM; record elapsed time, memory, and cost
- [ ] Sketch the state machine (states and legal transitions) in LangGraph
- [ ] Write the workflow 1 config and the first 25 cases with code-computed expected outcomes
- [ ] Add `qwen3` to ModelLens's architecture map and test it on a Qwen3 checkpoint
- [ ] Shortlist candidates for workflows 2–5
- [ ] Talk to at least two people who fine-tune open models
