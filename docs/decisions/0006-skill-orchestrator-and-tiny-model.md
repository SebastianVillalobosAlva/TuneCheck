# 0006. A skill as the front door, the orchestrator as planned, and a tiny model to try it

Date: 2026-11-11
Status: proposed

Proposed by Sandbox (`@sv642-hub`) after the progress meeting with the professor on
2026-11-11. The orchestrator, the service and the skill touch Platform's section
(`@ishikagobin`); serving the tiny model is Training's (`@verness`). Platform,
Training and the team decide. Nothing in this record is built.

## Context

In the meeting the professor suggested three changes:

1. Use TuneCheck as a tool inside Claude Code or Codex, through an MCP server, not a
   web UI. Decision record 0004 (PR #46, Training) already proposes this: an MCP
   server that starts and reads runs, with suite approval and the developer's
   decision kept as commands a person types (hard rule 3). This record does not
   repeat it, and assumes 0004's option C.
2. Replace the orchestrator agent with a skill: instructions that teach Claude Code
   or Codex to run TuneCheck.
3. Make it runnable by someone who downloads it from GitHub. The sandbox is Python
   running in memory and runs anywhere; the course's ~900 tests run on GitHub on
   every change. The model being tested is the hard part: Qwen3-8B needs a GPU.
   Today a stranger without one can only run the scripted fake models.

Facts that constrain the choice:

- The plan has five agents, and the paper's architecture section is graded on "your
  agents, what each does, how they coordinate" (`DELIVERABLES.md`). The demo must
  show agent decisions and "the recovery from a failure".
- The orchestrator does two things (plan section 4): it turns the developer's request
  into a `RunConfig` and applies the request guardrail, and when a step fails it
  chooses among the legal next steps (retry, propose a smaller supported model, or
  stop). It never picks a move the state machine does not allow.
- The state machine itself is already built and on main (PR #14): 18 states, every
  move saved. It is not the orchestrator, and a skill does not replace it.
- Hard rule 1: agents act inside states, and nothing skips a state.
- The supported models are Qwen3-4B, 8B and 14B (plan section 5), all needing a GPU.

## Options considered

**The orchestrator**

| Option | Pros | Cons |
|---|---|---|
| Orchestrator only, as planned | Five agents we built; recovery is ours to show | Nothing runs real GPU jobs end to end until every handler is wired in; no easy way in for developers |
| Skill instead of the orchestrator | Least work | The orchestrator becomes Claude Code, which we did not build, so the paper has four agents of our own; failure recovery depends on the client model |
| Skill now, and its job list becomes the orchestrator's state list | Same cost as the next option | The state list already exists in code (PR #14), so this adds nothing |
| **Skill as the front door, and the orchestrator as planned inside** | Real GPU runs start before every handler is wired in; developers drive TuneCheck from their coding agent; we keep five agents and the recovery to show | Two pieces to build and document; the skill must not let the client model approve anything |

**The tiny model**

| Option | Pros | Cons |
|---|---|---|
| No tiny model | No work | A stranger can try only the scripted fakes |
| Qwen3-0.6B on a laptop | Smallest and fastest | Its tool calls may be too poor to show anything but failures |
| **Qwen3-1.7B on a laptop, through Ollama** | Same family, chat template and tool-call format as Qwen3-8B; runs without a GPU; Ollama serves the same OpenAI-style API our vLLM connector already speaks | Weaker than 8B; untested with our connector; serving a Qwen3 LoRA adapter on Ollama is unverified |
| vLLM on CPU | Same runtime as the real runs | Slow and awkward to install on a laptop |

## Decision

Proposed:

- **A skill is the front door.** It lives in the repo and teaches Claude Code or Codex
  to run TuneCheck through 0004's MCP tools. When a suite needs approval or a run
  needs the developer's decision, the skill tells the person which command to type.
  It never approves anything itself.
- **The orchestrator stays as planned.** It keeps every job plan section 4 gives it:
  turning the request into a `RunConfig` behind the guardrail, choosing a legal next
  step when a step fails, and never making a move the state machine does not allow.
  Nothing is taken out of it. The skill replaces the web UI as the way in, not any
  part of the orchestrator. `start_run` hands the request to it, as 0004 says.
- **The skill works in two stages.** Until a state's real handler is plugged in, it
  may call that section's public code directly, for early experiments such as eval 1's
  first labels or the base model's runs. Numbers in the paper come only from runs that
  go through the state machine, so every step is saved and none is skipped.
- **Qwen3-1.7B served by Ollama is a tiny "try it" model**, with 0.6B as the fallback
  if 1.7B is too slow on a laptop. It is added to the supported list for trying
  TuneCheck only. Every reported number stays on Qwen3-8B.

## Consequences

| Who | What changes |
|---|---|
| Platform | Builds the orchestrator as planned, guardrail included. With 0004, the web UI and probably the service VM drop out. Writes the skill, or agrees who does |
| Training | Serves Qwen3-1.7B through Ollama and documents it in the README; says whether a candidate adapter can be served next to it on a laptop |
| Sandbox | Checks that the runner and scorer work against the Ollama server, with a test that skips when no server is running; reviews the skill's steps against the suite rules |
| Audit | Nothing, apart from reviewing the skill's report step |
| Everyone | The plan's "web service" and "supported models" lines change; the diagram gets the new items |

- **Easier:** developers use TuneCheck from where they already work; a stranger can
  run one real model on a laptop; GPU experiments start sooner; the demo shows
  Claude Code calling our tools and our orchestrator recovering from a failure.
- **Harder:** two front-end pieces to document (the skill and the commands a person
  types); runs made before the handlers are wired in have to be kept apart from
  reported ones.
- **Open:** whether a base and a candidate can both run on a laptop. Whether Ollama
  can serve our Qwen3 LoRA adapters, and in what form, is unverified, so the first
  laptop path may run the base model alone, which still exercises the sandbox and
  scorer. Hard rule 5 still applies
  to any comparison: both arms in the same runtime and precision.
- **Confirm with the professor** that Claude Code plus our skill, with our own
  orchestrator inside, counts as our multi-agent design.
- **Revisit** if Qwen3-1.7B cannot make valid tool calls on workflow 1, or if user
  interviews show developers would not install an MCP client.
