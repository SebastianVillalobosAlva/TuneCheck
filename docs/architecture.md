# Architecture

**Fill this in before you write much code.** The abstract committed you to an
architecture; this is where it becomes concrete enough to build and to review.

Keep it current. At the end of the semester this becomes the system architecture
section of the paper, and a doc that disagrees with the code is worse than no doc.

## The problem

<!-- One paragraph. What breaks today, who it hurts, why it matters. Lift from your
proposal and sharpen it. -->

## System diagram

What each part of TuneCheck is, who owns it, and whether it is built on main, in
an open pull request, or missing. It is drawn from
[img/architecture.yaml](img/architecture.yaml), so it can be kept current by
whoever builds something, and the test suite fails if the drawing and the data
disagree.

![TuneCheck architecture, marked with what is built](img/architecture.svg)

**To update it:** edit `docs/img/architecture.yaml` (the statuses and the rules
for using them are at the top of that file), then redraw:

```bash
uv run python docs/img/render_architecture.py
```

Commit the YAML and the SVG together. Each pull request updates only its own
items, marking them `pr` with its number. Once a week, one person marks merged items
`built`, adds new pull requests, and sets `as_of` to the main commit checked
against. If the SVG conflicts when you merge main, take either side and redraw it.

## The agents

| Agent | What it decides | Tools it can call | Model | Why that model |
|---|---|---|---|---|
| | | | | |

A reviewer will ask why each one is an agent rather than a function. Have an answer. A
fixed control flow makes it a workflow, which is a fine thing to build and to say.

## How they coordinate

<!-- One orchestrator and workers? A chain? Agents talking to agents? Say who holds the
plan and who decides the work is finished. -->

## Tools and data

Every way your agents reach the world. A local tool is a function in your process. A
remote tool is an HTTP call, an MCP server, or another team's agent over A2A.

| Tool or source | Kind | Auth | Confirmed reachable? |
|---|---|---|---|
| | local / HTTP / MCP / A2A | | |

For each one, say why it is a tool the model chooses to call rather than a step you
hardcoded.

Confirm reachability early. Proposals come back when a data source turns out to be
unreachable, and week six is a painful time to find out.

## Context strategy

<!-- What goes in the prompt every call, what gets retrieved just in time, and what
happens when the conversation outgrows the window. Agents should fetch what they need
through tools rather than carrying everything in the prompt. -->

## Guardrails

| What you constrain | How | How you show it working |
|---|---|---|
| | | |

"Shown working" means a test or an eval slice that demonstrates the constraint holding,
not a sentence saying you added one.

## Termination and budget

<!-- Max iterations, token or dollar ceiling per task, timeouts. What happens when a
tool fails. These are the things that turn a demo into software. -->

## Deployment

<!-- Where it runs: local VM, EC2, container. How someone else starts it. -->

## Known risks

| Risk | Likelihood | What you do about it |
|---|---|---|
| | | |

Carry forward the biggest risk from your proposal, and keep this table honest as new
ones appear.
