# TuneCheck work plan

Owners confirmed on October 13, 2026.

| Section | Owner | Interview story |
|---|---|---|
| 1. Platform | Ishika Gobin (`@ishikagobin`) | Multi-agent orchestration, state machines, backend, deployment |
| 2. Training | Verness Chin (`@verness`) | Fine-tuning pipelines, GPU serving, MLOps |
| 3. Sandbox | Sebastian Villalobos (`@sv642-hub`) | Agent evaluation environments, deterministic scoring |
| 4. Audit | Sharanya Atluri (`@saiatl2354`) | Evaluation analysis, regression detection, interpretability |

## Kickoff (day 1–2, whole team)

- Confirm owners and fill in names here, in `AGENTS.md`, and in `.github/CODEOWNERS`.
- Agree on the first version of the contracts (see `src/tunecheck/contracts/AGENTS.md`).
- Decide how "held out by scenario type" is defined.

## Integration milestone

**End of week 2 (October 26), the day before course check-in 1: one request on workflow 1 goes through every state and produces a saved before/after report.** Every section can use stubs and fakes. This is the most important date in the project; if it slips, cut scope immediately.

## Week by week

Week 1 is October 13–19, 2026, so the course milestones land on our week boundaries: check-in 1 (Oct 27) right after week 2, check-in 2 (Nov 17) right after week 5, final submission (Dec 5) in week 8, presentation Dec 8. Each section tracks its own progress in a checklist in its `AGENTS.md`.

| Week (dates) | 1. Platform | 2. Training | 3. Sandbox | 4. Audit |
|---|---|---|---|---|
| 1 (Oct 13–19) | State machine skeleton with stub agents; run database; TuneCheck set up on the GPU VM (was: a basic service VM); elapsed time and cost logged from the first run | Confirm GPU access; 8B tool-use pilot on the actual GPU (optional 4B pipeline check first); one QLoRA job end to end | Sandbox engine for workflow 1; permission oracle; scorer v0 with tests; Qwen3 support in ModelLens (Sebastian's repo, for Audit) | Pin ModelLens with Qwen3 support; report schema draft; plan regression candidates; well-prompted baseline prompt |
| 2 (Oct 20–26) | **Integration milestone** | **Integration milestone** | **Integration milestone** | **Integration milestone** |
| 3–4 (Oct 27–Nov 9) | Orchestrator failure handling; request guardrail | Data agent; resumable training; vLLM base + adapter serving; preflight check | Engine generalized to configs; eval builder with human approval; workflow 1 suite frozen | Auditor agent; build regression candidates with Training; verify each one independently |
| 5 (Nov 10–16) | MCP server with pause and resume (decision record 0004); TuneCheck on the GPU VM; the skill (decision record 0006); cost and latency reporting | Fine-tunes across workflows | Review workflow 2–5 configs | Full behavioral comparisons |
| 5–6 (Nov 10–23) | MCP tools show reports and run history | Support probe runs (merged adapters) | Practitioner review of cases | ModelLens probe on held-out families |
| 6 (Nov 17–23) | Fix what the scores reveal (all) | | | |
| 7 (Nov 24–30) | Independent rerun, failure analysis, documentation (all) | | | |
| 8 (Dec 1–7) | Demo video; deployment docs | Reproducibility: a stranger can run it | Evaluation section of the paper | Results and probe section; poster |

## Workflows 2–5

The team picks workflows 2–5 in week 3. **Each owner writes one workflow config** (Platform: 2, Training: 3, Sandbox: 4, Audit: 5), and the Sandbox owner reviews all of them. That spreads the load and gives everyone evaluation-design experience.

## Paper, slides, poster

Everyone writes the section of the paper for the part they own. The final week is shared.
