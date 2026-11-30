# 0009. The agents run on a model we host, on a second instance

Date: 2026-11-24
Status: accepted on 2026-11-29 by the project owner. The auditor pilot passed 10/10 on Gemma 4 E4B on 2026-11-29. Supersedes item 4 of 0008 (Claude Sonnet 5.5 for all five agents).

## Context

0008 named Claude Sonnet 5.5 as the agents' model. Sebastian chose it on 2026-11-18
as a placeholder, to unblock end-to-end testing, not as the final agents' model. The
team never discussed it, and 0008 itself left open who owns the API key and budget.
Nothing in `src/` calls a hosted model yet (Nov 23 GPU smoke run, #120), so changing
it now costs no rework.

What forced the question:

- **Architecture is part of the grade.** The project should show that we host and
  serve the models the agents use, not only the model under test. The course brief
  asks us to say why we chose local or hosted models and how we serve them.
- **The GPU is full.** Qwen3-8B in bf16 with its adapter uses about 18.3 of the 20 GB
  on the Jetstream2 `g3.large` slice (smoke run). Nothing else fits beside it.
- **Independence.** The text judge must come from another model family than the model
  under test (0008), and an auditor from the same family as Qwen invites the same
  question.
- **Experience.** Sebastian has used Llama 3.2 3B for agent work and found it too weak.

## Options considered

| Option | Pros | Cons |
|---|---|---|
| Claude Sonnet 5.5 (0008) | Strongest tool use; no hosting work | Paid API and a key someone must own; shows nothing about hosting |
| Qwen for the agents | One model family to serve | Same family as the model under test; no GPU room beside it |
| Llama 3.2 3B | Small, tool calling in vLLM | Weak at multi-step agent work in Sebastian's experience |
| **Gemma 4 E4B, self-hosted** | Another family from Qwen; small; vLLM has a dedicated Gemma 4 tool-call parser | Unpiloted on our tasks; small models write weaker explanations |
| Phi-4-mini, self-hosted | Another family; vLLM has a `phi4mini` tool-call parser | Same small-model limits; fallback if Gemma 4 fails the pilot |

## Decision

1. **Orchestrator:** Claude Code (or Codex) with our skill and MCP server, as 0006
   describes. The state machine stays in code, so it chooses only legal next steps.
2. **The other four agents** (data, training, eval builder, auditor) share one
   self-hosted model: **Gemma 4 E4B**, pinned to a Hub commit, with **Phi-4-mini** as
   the fallback. A short pilot picks between them, as in the week 1 tool-use pilot:
   one eval builder run and one auditor report on the dev suite, each model.
3. **Two instances, as in the ML App Deployment course:** the existing GPU instance
   serves only the models under test (vLLM, Qwen3-8B and adapters). A second instance
   runs TuneCheck's state machine, its database, and the agents' model. A small GPU
   slice with vLLM if the allocation allows, otherwise a CPU instance with Ollama.
4. **Claude stays optional.** The skill may let a developer point the agents at a
   hosted Claude model. Reported runs use the self-hosted model.

## Pilot checks (from Training's review, #124)

The pilot settles these before the team accepts this record:

1. **Tool-call parsing.** Pin vLLM 0.32.0, the version the GPU instance already runs,
   and check that it parses Gemma 4 E4B's tool calls on our tools before any other
   pilot work. If it does not, try Phi-4-mini with the `phi4mini` parser next.
2. **The pilot needs the second instance.** The GPU slice has no room beside
   Qwen3-8B (see Context), so the agent instance comes first.
3. **Cost.** Estimate the GPU hours of a second slice for the rest of the term, from
   the allocation, before asking for it. If the allocation cannot cover it, the CPU
   instance with Ollama is the plan, and the pilot measures its latency per agent
   state.

## Consequences

- No API key or paid budget is needed; 0008's open "who owns the key" item closes.
- Every agent call is logged with the agents' model, its revision, and the instance
  it ran on, like the model under test (hard rule 8). Platform logs latency per
  agent state, which also feeds `benchmarks/`.
- The agents' model is not Qwen, so the text judge and the auditor stay independent
  of the model under test.
- A 4B auditor writes weaker explanations than Sonnet would. Scores come from code
  and the auditor cannot change them (hard rules 2 and 4), so the risk is shallow
  findings, not wrong numbers. The paper says so.
- New work: the second instance (Platform, with Training for serving), a model client
  every agent uses (shared, with each section wiring its agent), the pilot, and
  updating 0006 and the plan's stack table.
- **Revisit** if neither small model passes the pilot. The next step is a larger
  self-hosted model on the agent instance, not a hosted API.
