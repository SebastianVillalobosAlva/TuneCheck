# AGENTS.md

Instructions for AI coding agents working in this repository. Human teammates: start
with [README.md](README.md).

Keep this file current. An agent reads it every session, so one correction here saves
five repeated mistakes.

## What this repo is

TuneCheck: a multi-agent system that fine-tunes a Qwen3 model and audits base vs. fine-tuned on the **actions** they take in a sandboxed tool-using workflow. DSAN 6725 Fall 2026 final project, plus the five deliverables the course requires (see [DELIVERABLES.md](DELIVERABLES.md)). **Team of four, eight weeks.**

- **Full plan (source of truth):** `docs/tunecheck-project.md`
- **Architecture diagram:** `docs/tunecheck-diagram.png` (section 4 of the plan describes it in text)
- **Who owns what and when:** `docs/workplan.md`
- **What is built, in review, or missing:** `docs/img/architecture.svg`, drawn from `docs/img/architecture.yaml` (see `docs/architecture.md`)

Read the plan before making design decisions. If this file and the plan disagree, the plan wins; flag the conflict to the person you're working with. If the plan and the course requirements (`DELIVERABLES.md`, `EVALUATION.md`) disagree, flag it to the team.

## Key terms

| Term | Meaning |
|---|---|
| Base model, candidate | The model before fine-tuning, and the fine-tuned version being audited |
| Adapter (LoRA, QLoRA) | The small set of extra weights fine-tuning produces; loaded on top of the base model |
| Workflow | A task with its tools, permissions, and starting state, written as a YAML config (plan section 3) |
| Case, suite | One test situation; the set of cases for a workflow. A frozen suite never changes once approved |
| Episode | One model attempting one case: the full trace of messages and tool calls |
| Scorer | Code that grades an episode. Never an LLM |
| State machine | The fixed list of steps every run goes through (plan section 4) |
| Contract | A shared data format (a Pydantic model) in `src/tunecheck/contracts/` |
| Fake, stub | A stand-in that returns canned data so others can build before the real code exists |
| Scenario family, held out | A group of similar cases; held-out families are used only for final numbers, never during development |
| Regression | Something the candidate does worse than the base, such as taking a forbidden action |
| Probe | A small classifier trained on the model's internal activations |

## The four sections

| Section | Directory | Owns | Owner |
|---|---|---|---|
| 1. Platform | `src/tunecheck/platform/`, `src/tunecheck/main.py`, `deploy/`, `benchmarks/` | State machine, orchestrator agent, request guardrail, run database, MCP server and skill, running on the GPU VM, cost and latency logging | Ishika Gobin (`@ishikagobin`) |
| 2. Training | `src/tunecheck/training/` | Data agent, training agent, preflight check, vLLM serving, GPU jobs, artifact versioning | Verness Chin (`@verness`) |
| 3. Sandbox | `src/tunecheck/sandbox/`, `workflows/`, `suites/`, `evals/` (with Audit) | Sandbox engine, permission oracle, scorer, eval builder agent, suite freezing | Sebastian Villalobos (`@sv642-hub`) |
| 4. Audit | `src/tunecheck/audit/`, `experiments/`, `evals/` (with Sandbox) | Auditor agent, report content, regression candidates, evaluation analysis, ModelLens probe | Sharanya Atluri (`@saiatl2354`) |
| Shared | `src/tunecheck/contracts/` | Data schemas every section builds against | Everyone |
| Shared | `src/tunecheck/agent_model/` | The one client every agent uses to reach the self-hosted agents' model (decision 0011); no workflow, scoring or run logic | Everyone |

Each section directory has its own `AGENTS.md` with that section's scope, interfaces, and deliverables. Read it before working in that directory.

## Layout

| Path | What is in it |
|---|---|
| `src/tunecheck/` | The system. One subpackage per section plus `contracts/`; entry point `main.py` |
| `workflows/`, `suites/` | Workflow configs and frozen test suites (Sandbox) |
| `configs/` | Run configs |
| `experiments/` | Regression candidates and analysis (Audit) |
| `deploy/` | Deployment (Platform) |
| `evals/` | The eval set, harness, baseline, judge. **The highest-weighted deliverable** |
| `benchmarks/` | Latency, throughput, cost per task |
| `docs/` | The plan, the work plan, `architecture.md`, and one decision record per significant choice |
| `deliverables/` | Paper, poster, slides, demo |
| `tests/` | pytest, with one folder per section |

## Commands

```bash
uv sync --all-extras                      # install, including dev extras
uv run python -m tunecheck.main --help    # the system
uv run python -m evals.harness            # evals against your system
uv run python -m evals.baseline           # the comparison
uv run pytest                             # tests
uv run ruff check . && uv run ruff format .
```

## Team rules

1. **Stay in your section.** Only edit files in the section you're working on. If you need a change in another section, stop and describe the change so the owner can make it (or open an issue).
2. **Contracts are shared.** Changes to `src/tunecheck/contracts/` need a pull request approved by every section that uses the changed schema. Never change a contract silently to make your code work.
3. **Build against contracts, not against other sections' internals.** Import only from `tunecheck.contracts`, from `tunecheck.agent_model` (the shared model client, decision 0011), and from another section's documented public interface.
4. **Every section ships a fake.** Each section provides a stub implementation of its public interface early, so others can develop and test without waiting.
5. **Branch per task, pull request per change.** No direct commits to `main`. At least one other teammate reviews.

**Section lock.** A Claude Code hook (`.claude/hooks/section_lock.py`) blocks edits outside your section. Set it before starting Claude Code with `export TUNECHECK_SECTION=platform` (or `training`, `sandbox`, `audit`; `all` is for repo-wide setup only), or put the section name on one line in `.claude/section.local` (gitignored). Every section may edit `src/tunecheck/contracts/`, `tests/contracts/`, `src/tunecheck/agent_model/`, `tests/agent_model/`, `deliverables/`, `docs/architecture.md`, `docs/decisions/`, and `docs/img/`, but contract changes still need PR review. Add dependencies with `uv add`, not by editing `pyproject.toml` (the hook blocks direct edits to root files). The hook does not catch file writes made through shell commands, so CI and code-owner review remain the backstop. A second hook (`.claude/hooks/main_guard.py`) blocks `git commit` on `main` and `git push` to `main`; work on a branch and open a pull request.

**Git hooks, for every tool.** Codex, other agents, and the terminal do not run the Claude Code hooks. The git hooks in `.githooks/` apply the same rules when you commit and push: no commits on `main`, no commits that touch another section's files, no pushes to `main`. Turn them on once per clone with `git config core.hooksPath .githooks`.

## Starting a session

When someone opens a session with a short request such as "start working" or "what's next", do this before anything else:

1. Find their section: `TUNECHECK_SECTION`, or else the first line of `.claude/section.local`. If neither is set, ask which section they own (see the table above) and offer to write it to `.claude/section.local`.
2. Read `src/tunecheck/<section>/AGENTS.md` in full. Codex and other tools do not load it on their own when you start at the repo root.
3. Check the repo. Run `git status`; if there is no work in progress, `git switch main && git pull`. Check that `git config core.hooksPath` prints `.githooks`; if not, ask them to turn the git hooks on (or to let you run the command).
4. Run `uv sync --all-extras` and `uv run pytest` so you start from a passing state.
5. Read the architecture diagram, `docs/img/architecture.yaml`, to see what is built, in review, and missing around the item. Update only your own items, in your own pull request (see "Before you say a task is done"). Leave other people's items and the `as_of` line alone: one person refreshes those once a week, so open pull requests do not all edit the same lines.
6. Find the first unchecked item under "Progress", earliest week first. Explain it in plain words and confirm it is what they want to work on. Then create a branch named `<section>/<short-task>`.
7. Follow "Helping a teammate with their section" below.

**Items marked (you) or (team).** A **(you)** item needs a person: accounts, access, credentials, hardware, payments, talking to people, or graded writing. Never attempt it or fake it with placeholders; walk the person through it and record the result they give you. A **(team)** item needs a team decision; draft a proposal for the team and do not decide it.

## Helping a teammate with their section

Teammates come from different backgrounds, and some are newer to Python, agents, or ML tooling. When you work with someone on their section:

1. Start from their section's `AGENTS.md`. Find the first unchecked item under "Progress" and confirm that is what they want to work on.
2. Before writing code, explain in plain words what the item is, why the project needs it, which sections depend on it, and which part of the plan it comes from.
3. Break the work into small steps that each end in something they can run and see: a test, a command, or printed output.
4. After each change, say what the code does and how to check it. They present this work and must be able to explain any line of it (course honor code), so prefer simple code they can follow over clever code.
5. When an item is done, tick it in the section's `AGENTS.md` in the same pull request.
6. Do not write the paper, the analysis, or other graded prose for them. Help them outline, check facts and numbers, and review.

## Hard rules for the system (do not break these)

1. **The state machine is code.** States and legal transitions are defined in code, and every transition is persisted. Agents act inside states and choose only among legal next steps. No agent may skip a state, especially `PREFLIGHT`.
2. **Scores come from code, never from an LLM.** The scorer computes task success, tool-call validity, permission violations, state changes, and escalations deterministically. An LLM judge is allowed only for text quality and must be validated against hand labels.
3. **Expected outcomes come from code.** The eval builder may draft cases, but expected outcomes are computed from the workflow's permission rules and environment. A human approves before a suite is frozen.
4. **The auditor explains, never changes scores.**
5. **Base and candidate always run in the same runtime, at the same precision, on the same frozen cases and starting state.** Record runtime, precision, and thinking mode in every run.
6. **Workflows are config files, not code.** One sandbox engine; adding a workflow must not require new engine code.
7. **Attempted and executed actions are logged separately.**
8. **Everything is versioned:** base model, dataset revision, adapter hash, suite revision, config. A report without versions is a bug.
9. **No real side effects.** All tools act on the simulated environment only.

## Open decisions (ask, don't decide)

- Workflows 2–5 (only workflow 1, customer support, is defined).
- Whether "held out by scenario type" means cases within each workflow, or one entire held-out workflow.
- Which hosted model the five agents use.
- Whether Claude Code or Codex with our skill, and our own orchestrator inside, counts as our multi-agent design, and whether running TuneCheck and its agents on the Jetstream2 GPU VM meets the course's "the agents run on a VM". Sandbox asks the professor (decision record 0006).
- GPU provider (Jetstream2 unconfirmed; fallback is pay-per-use GPU jobs).
- Reference model is **provisionally** Qwen3-8B, pending the week 1 tool-use pilot: 8B on representative tasks on the actual GPU, with 4B only as an optional quick pipeline check. If 8B struggles, check the prompt, tool-call parser, and serving setup before considering 14B.
- How TuneCheck maps onto the course `evals/` deliverable: what the eval set, the baseline, and the metrics are. Audit and Sandbox propose it before check-in 1.

## Stack

| Piece | Choice | Status |
|---|---|---|
| Package manager | uv, Python 3.12 | Decided (course template) |
| Schemas | Pydantic models in `src/tunecheck/contracts/` | Proposed |
| State machine | LangGraph, run state persisted to a small database | Proposed |
| Fine-tuning | QLoRA (PEFT + bitsandbytes), one fixed recipe | Decided |
| Audit inference | vLLM serving base + LoRA adapter on the same base weights | Decided |
| Probe | ModelLens on Transformers, adapter merged before analysis | Decided |
| Artifacts | Private Hugging Face Hub repos for adapters and datasets | Proposed |
| Agents | One pinned hosted model for all five | Model TBD |
| Front end | An MCP server (over SSH to the GPU VM) and a skill for Claude Code or Codex; approvals are commands a person types; no web UI | Accepted by Sandbox and Training; Platform to confirm (decision records 0004, 0006) |
| Laptop model | Qwen3-1.7B on Ollama, for trying TuneCheck without a GPU; every reported number stays on Qwen3-8B | Accepted by Sandbox and Training; Platform to confirm (decision record 0006) |

Pin every dependency version, including ModelLens.

## Shared conventions

- Every section's public interface has tests.
- Never mix development and final held-out cases; final cases are split by scenario family.
- Report failed runs and invalid tool calls; never silently drop them.
- Keep claims modest in code comments, docs, and reports: TuneCheck does not certify safety or legal compliance.

## Rules that matter here

**Never weaken an eval to make it pass.** If a change drops the score, that is the
eval working. Report the drop. Do not adjust the scorer, and do not drop the hard
examples. Changing the eval set mid-project invalidates every earlier comparison, so
if it has to change, log it in `evals/dataset/README.md` with the date and reason.

**Re-run the evals when you change the system's behaviour**, and commit the results
file. The score history is a graded artifact.

**Keep secrets out of the repo.** Keys go in `.env`, which git ignores. `.env.example`
lists the variable names only.

**Leave model weights and large binaries out.** Git ignores `*.gguf`, `*.safetensors`,
and `models/`. The repo has to stay quick to clone.

**Cap the loop.** Any agent loop needs a hard iteration ceiling and a budget ceiling,
passed as arguments rather than hardcoded, because the harness and benchmarks set them.

**Tool docstrings are prompts.** Most frameworks derive the schema the model sees from
the function signature and docstring. Write them for the model as well as the reader:
what the tool is for, when to use it, what it returns, what it does not cover.

## Python style

- Type hints on every signature, one parameter per line
- Google-style docstrings on public functions
- Private helpers prefixed `_`, placed at the top of the file
- `logging`, never `print`, for diagnostics, with this configuration:

```python
logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
```

- `pathlib.Path` for filesystem work
- Functions under about 50 lines; `main()` is control flow only
- Prefer early returns over deep nesting
- `uv` for packages, never `pip`

## Writing style, for prose in this repo

Applies to the README, the paper, the docs, and commit messages.

- Plain words over long ones. Active voice. Cut anything that carries no weight
- No em dashes, no emoji
- Every claim about performance carries a number: `68.5% (n=200, 95% CI 61.8-74.5)`,
  not "performs well"
- Say what happened and what it means. Skip the vision

## Git

- Branch per piece of work, pull request into `main`. No direct commits to `main`
- Commit messages say what changed and why
- Do not add yourself as a commit co-author. Agents assist; humans author
- Every team member needs commits in the history. The git log is the contribution record

## Before you say a task is done

```bash
uv run ruff check . && uv run pytest
```

And if the change touched the system's behaviour, re-run the evals and commit the
results.

If the change builds, starts, or finishes part of the system, update its items in
`docs/img/architecture.yaml` in the same pull request: mark each `pr` with its
number, or add the item if it is not there. The weekly refresh marks it `built`
once it is on main. Redraw with `uv run python docs/img/render_architecture.py` and
commit the YAML and the SVG together. The test suite fails if they disagree. If the
SVG conflicts when you merge main, take either side and redraw it.

### Before you ask for review, try to break it

Tests written next to the code tend to confirm what you meant. Before a pull request
goes to a teammate, attack the change the way a reviewer would:

1. **Every rule gets both sides.** For each rule the change adds or touches (permissions,
   scoring, expected outcomes, guards), write a test where a wrong agent or bad input
   fails, and one where the right one passes.
2. **Use the public entry point.** Call functions the way another section will, not only
   through fixtures that already supply the right inputs.
3. **Feed it bad input.** Wrong types, missing or extra arguments, empty lists, zero
   limits, ids that do not exist, cases no agent could pass. Expect a recorded failure or
   a clear error, never a crash or a silent pass.
4. **Check the record matches what happened.** Every attempt kept, failed runs kept,
   nothing counted twice, nothing counted that did not happen.
5. **Bump versions when rules change.** If a documented rule changes (a `*_VERSION`
   constant, a contract, a scoring rule), bump its version so results from before and
   after can be told apart.
6. **Run the team review, `/pstack:interrogate`, when a mistake would change a score,
   a verdict, a contract, or a number we report.** That means the scorer, expected
   outcomes, the flag, contracts, metrics or statistics code, and guards that return pass
   or block (preflight, data check, serving check, request guardrail). Test-only fixes,
   docs, diagrams, wording, and plans that already had a review round do not need it;
   steps 1 to 5 are enough there. It costs a lot of usage, so when in doubt, ask the
   person. It starts independent reviewers that try to break the change and returns a
   verdict: act on, consider, noted, dismissed. Fix every "act on" item, or say in the
   pull request why not, before you push. Only a person can start it, so an agent asks
   the person to type `/pstack:interrogate`. One-time setup is in the README ("Install
   the review tool").
7. **Say what you tried.** List in the pull request what you tried to break, what the
   review found, and what you fixed. If you skipped `/pstack:interrogate`, say why.
