# AGENTS.md

Instructions for AI coding agents working in this repository. Human teammates: start
with [README.md](README.md).

Keep this file current. An agent reads it every session, so one correction here saves
five repeated mistakes.

## What this repo is

A DSAN 6725 Fall 2026 final project: an agentic AI application, plus the five
deliverables the course requires. See [DELIVERABLES.md](DELIVERABLES.md).

**Replace this section** with a paragraph describing what your system does, once you
know. An agent that understands the domain writes better code.

## Layout

| Path | What is in it |
|---|---|
| `src/project/` | The system. Agents in `agents/`, tools in `tools/`, entry point `main.py` |
| `evals/` | The eval set, harness, baseline, judge. **The highest-weighted deliverable** |
| `benchmarks/` | Latency, throughput, cost per task |
| `docs/` | `architecture.md` plus one decision record per significant choice |
| `deliverables/` | Paper, poster, slides, demo |
| `tests/` | pytest |

## Commands

```bash
uv sync                                   # install, including dev extras
uv run python -m project.main --help      # the system
uv run python -m evals.harness            # evals against your system
uv run python -m evals.baseline           # the comparison
uv run pytest                             # tests
uv run ruff check . && uv run ruff format .
```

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
