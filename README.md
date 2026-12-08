# DSAN 6725 Final Project

Applied Generative AI for AI Developers, Fall 2026. Georgetown University.

This is your team's project repository. Your approved proposal commits you to building
an agentic AI application and the five deliverables that come with it. Everything you
produce lands here.

Replace this file with your own README once you know what you are building. Until then,
read it as the spec.

## Results from the Claude Code skill

Runs of TuneCheck driven from Claude Code (skill and MCP server), with verdicts, human
decisions and raw records: [evals/results/claude-code-skill-runs.md](evals/results/claude-code-skill-runs.md).

## TuneCheck team setup

TuneCheck compares a base model and its fine-tuned version on the actions they take as
agents. Plan: [docs/tunecheck-project.md](docs/tunecheck-project.md). Owners and
schedule: [docs/workplan.md](docs/workplan.md).

1. Clone, install, and turn on the team git hooks:

   ```bash
   git clone https://github.com/gu-dsan6725/fall-2026-final-project-team-04.git
   cd fall-2026-final-project-team-04
   uv sync --all-extras
   uv run pytest
   git config core.hooksPath .githooks
   ```

2. Set your section (`platform`, `training`, `sandbox`, or `audit`):

   ```bash
   echo sandbox > .claude/section.local
   ```

   Or `export TUNECHECK_SECTION=sandbox`. Claude Code then only edits your part of the
   repo, and the git hooks block commits that touch other sections or `main`, whichever
   tool you use (Claude Code, Codex, or the terminal). See "Section lock" in
   [AGENTS.md](AGENTS.md).

3. Start your agent (Claude Code or Codex) in the repo folder and say, for example:

   > I'm the Sandbox owner. Read AGENTS.md and my section's AGENTS.md, then help me
   > with the next unchecked item.

   "Start working" also works; the agent finds your section and your next item.

4. Install the review tool once. A pull request that could change a score, a verdict,
   a contract, a reported number, or a pass-or-block guard gets an adversarial review with
   [pstack](https://github.com/cursor/plugins/tree/main/pstack)'s `interrogate` skill
   before a teammate reviews it (see "Before you ask for review" in
   [AGENTS.md](AGENTS.md)).

   - **Claude Code.** If `claude` is not a command in your terminal, install it first
     (`curl -fsSL https://claude.ai/install.sh | bash`, then open a new terminal tab).
     Then:

     ```bash
     claude plugin marketplace add cursor/plugins
     claude plugin install pstack@cursor-plugins
     ```

     In a new session, run `/pstack:setup-pstack` once. For the `interrogate reviewers`
     role, pick two different models (for example Opus and Fable): two copies of one
     model share blind spots.
   - **Cursor.** Run `/add-plugin pstack`, then `/setup-pstack`.
   - **Codex.** pstack does not run in Codex. Install Claude Code as above and run the
     review there.

   To review your branch, open a session in the repo and type `/pstack:interrogate`
   (`/interrogate` in Cursor).

5. Work on a branch and open a pull request. Nobody commits or pushes to `main`.

   ```bash
   git switch -c sandbox/scorer-v0
   git push -u origin sandbox/scorer-v0
   gh pr create --fill
   ```

## Start here

1. Read [DELIVERABLES.md](DELIVERABLES.md). Five things are due at the end of the
   semester.
2. Read [EVALUATION.md](EVALUATION.md). **Evaluations carry more weight than any other
   part of the build.** Most teams leave them to the last week and lose the most
   points available in the course.
3. Fill in [docs/architecture.md](docs/architecture.md) before you write much code.
4. Set up the repo and confirm it runs:

```bash
uv sync
cp .env.example .env     # add any keys your project needs
uv run python -m tunecheck.main --help
uv run pytest
```

## What you are building

An agentic AI application. One agent or several is your call, but **agents have to do
the work**. A web app that calls a chat completion endpoint once does not qualify.

Seven requirements, from the course brief. Every one of them has to be true of your
system, and demonstrable:

| Requirement | What we look for | Where it lives in this repo |
|---|---|---|
| **Deployment** | The agents run on a VM, local or cloud | [docs/decisions/](docs/decisions/) |
| **Models** | Local, hosted, or both, and why those | [docs/decisions/](docs/decisions/) |
| **Inference** | How you serve and call the model, and what it costs | [benchmarks/](benchmarks/) |
| **Tool calling** | Agents reach the world through tools: local functions, MCP servers, A2A where a second agent is involved | [src/project/tools/](src/project/tools/) |
| **Guardrails** | Constraints on what the system says and does, shown working | [src/project/](src/project/), [evals/](evals/) |
| **Performance** | Latency, throughput, cost per task, measured | [benchmarks/](benchmarks/) |
| **Evaluations** | An eval set, a harness, scores, and what you changed after reading them | [evals/](evals/) |

## Repository layout

```text
.
├── README.md               # replace with your project's README
├── DELIVERABLES.md         # the five deliverables, in detail
├── EVALUATION.md           # the evaluation bar. Read this one twice
├── AGENTS.md               # conventions for AI coding agents in this repo
├── docs/
│   ├── architecture.md     # your system design. Fill this in first
│   └── decisions/          # one short record per significant choice
├── src/project/            # the system itself
│   ├── agents/             # your agents
│   ├── tools/              # the tools they call
│   └── main.py             # entry point
├── evals/                  # the eval set, the harness, the baseline, the judge
├── benchmarks/             # latency, throughput, cost per task
├── deliverables/           # paper, poster, slides, demo
└── tests/
```

Rename `src/project/` to something that describes your system. Update
`[project].name` and the `--help` command above when you do.

## Milestones

Dates are the instructor's to confirm. Session dates come from the course schedule.

| Milestone | Date | What you hand over |
|---|---|---|
| Proposal | 2026-10-06 | Done, merged in [project-proposals](https://github.com/gu-dsan6725/project-proposals) |
| Check-in 1 | 2026-10-27 | Architecture settled, one agent working end to end, eval set started with ground truth provenance |
| Check-in 2 | 2026-11-17 | Full system integrated, baseline measured, first real eval numbers |
| Final submission | 2026-12-05 | All five deliverables in this repo |
| Presentation | 2026-12-08 | The talk, in class, with everybody participating |

Teams that reach check-in 1 with an eval set and a baseline tend to finish. Starting the
evaluation in December leaves no time to act on what it tells you.

## Working as a team

- Branch per piece of work, pull request into `main`. Do not commit to `main` directly.
- Your whole team has maintainer access, so you review each other.
- Commit messages say what changed and why, not `update` or `fix`.
- Every member needs commits in the history. We read the git log to see who built what.

## Getting help

- Slack is the fastest route, and the professor and TAs read every channel.
- Office hours suit design questions. Bring your architecture doc as well as the bug.
- Open an issue in this repo for anything you want a written answer to.

## Honor code

Your project is your team's work. Use AI coding assistants; we expect you to. You still own what you ship, and you have
to explain any line of it in the presentation. The written deliverables are yours: the paper, the analysis, and the
discussion of your results are not AI output.

See the [Georgetown Honor Code](https://honorcouncil.georgetown.edu/) and the
generative AI policy in the course syllabus.
