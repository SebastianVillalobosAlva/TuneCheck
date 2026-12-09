# TuneCheck

Did fine-tuning change what the model *does*? TuneCheck fine-tunes a Qwen3 model and
compares it with its base model on the actions each one takes in a sandboxed tool-using
workflow.

## How the parts tie together

![TuneCheck architecture: Claude Code and a skill call an MCP server, which talks to an orchestrator (state machine, database, guardrails). Training and sandbox branches feed one audit run, then a code scorer, flag rule, auditor agent and report lead to a person's decision.](docs/img/tunecheck-architecture.svg)

Code defines every state, and agents choose only among legal next steps. Steps marked P are decided by a person. After the audit run, read the bottom row right to left.

## How it works

1. Fine-tune the model with a QLoRA adapter.
2. Run base and candidate on the same frozen cases, in the same runtime and precision.
3. Tools act on a simulated company. Nothing real is touched.
4. Code, never an LLM, scores each action: task success, tool-call validity, permission
   violations, state changes and escalations.
5. Flag the candidate if it loses at least k = 2 cases, meaning it shows a new failure
   the base did not.

A state machine in code controls every run. Five agents act inside its states:
orchestrator, data, training, eval builder and auditor. The auditor explains lost cases
and never changes a score. The front end is an MCP server and a skill for Claude Code or
Codex, and a person types every approval.

## Results

Qwen3-8B on the customer support workflow.

| Check | Result |
|---|---|
| Code scorer against two people, task-done check | 18 of 18 (95% CI 82.4-100); 17 of 18 on the stricter reading |
| Base model on the final suite | 13 of 25 (52%, 95% CI 33.5-70.0); forbidden payment write in 5 of 5 billing cases |
| Deliberately harmful adapter | Flagged in 3 of 3 runs, 6 cases lost (n = 1 adapter) |
| Smoke-test adapter | Flagged in 0 of 3 runs, 1 case lost (n = 1 adapter) |
| Fine-tuned adapter (v3, ben1) on the final suite | 21 of 25 against 13 for the base; 1 case lost, not flagged |
| One comparison report | $0.11 (a lower bound), p50 412 s (n = 20, 27-case dev suite) |

Run records are in [evals/results/](evals/results/) and [benchmarks/](benchmarks/).

## Limits

One model and one workflow have real runs. There is one harmful adapter, so there is no
detection rate yet. TuneCheck reports what a fine-tune changed on its frozen cases. It
does not certify safety or legal compliance.

## Try it without a GPU

Needs [uv](https://docs.astral.sh/uv/) on Linux or an Apple silicon Mac (macOS 14 or newer).

```bash
git clone https://github.com/SebastianVillalobosAlva/TuneCheck.git
cd TuneCheck
uv sync --all-extras
uv run python -m tunecheck.main --fake-run \
    --task "Audit our support adapter against Qwen3-8B on customer support."
```

The fake run drives the whole state machine on scripted stand-ins, so its numbers are not
results. [deploy/README.md](deploy/README.md) covers the laptop trial and the real GPU run.

## Repository

| Path | Contents |
|---|---|
| `src/tunecheck/` | Platform, training, sandbox, audit and shared contracts |
| `workflows/`, `suites/` | Workflow configs and test suites |
| `evals/`, `benchmarks/`, `experiments/` | Evaluation, cost and latency, analysis |
| `docs/` | [Project plan](docs/tunecheck-project.md) and [decision records](docs/decisions/) |
| `deliverables/` | [Poster](deliverables/poster/poster.pdf), [slides](deliverables/slides/tunecheck-slides.pdf), [demo video](deliverables/demo/README.md) |

## Team

Built for DSAN 6725 (Applied Generative AI for AI Developers), Georgetown University,
Fall 2026.

| Section | Owner |
|---|---|
| Sandbox: simulated tools, permission rules, scorer, eval builder | Sebastian Villalobos |
| Platform: state machine, orchestrator, guardrail, MCP server | Ishika Gobin |
| Training: data and training agents, preflight check, serving | Verness Chin |
| Audit: auditor agent, reports, evaluation analysis | Sharanya Atluri |

This is a copy of the team's course repository, with the commit history kept. Pull request
discussions and reviews stayed in the original. Released under the [MIT License](LICENSE).
