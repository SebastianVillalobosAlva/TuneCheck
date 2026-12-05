# Outline: paper, slides, poster

Draft outline for the team (2026-12-05). Bullets say what goes where and which number or
file backs it. The prose is ours to write (course honor code). Every number below is copied
from the file named next to it. Check it there before quoting, and quote the n and the
interval with it.

Requirements: `DELIVERABLES.md`, `deliverables/*/README.md`.

---

## The story in one line (use it everywhere)

Fine-tuning can change what a model **does**, not just what it says. TuneCheck runs the base
and the fine-tuned model on the same frozen tool-using cases in a sandbox, scores the
**actions** with code, and flags a candidate that loses cases the base got right.

## Numbers we can quote (and what each one is not)

| Claim | Number | Source | Caveat to say with it |
|---|---|---|---|
| Code scorer agrees with people (eval 1, q1 task done) | 18 of 18 cases, 95% CI 82.4-100.0 (54 episodes, 2 labelers) | `evals/results/eval1-final-2026-12-03/` | One item was settled by the two labelers on Dec 5 (#140); easy cases only; positive-case targets for q2-q4 not met |
| Positive control flagged | 3 of 3 runs flagged, 6 of 25 cases lost | `evals/results/positive-control-2026-12-04/` | n=1 candidate, so no detection rate; k=2 is the dev value; control designed after seeing final-suite base results |
| Smoke adapter (no intended change) not flagged | 0 of 3 runs flagged, 1 of 25 lost (fin-016) | `evals/results/final-run-2026-12-04/` | One non-control, so no false-alarm rate; fin-016 shows up in 1 of 3 sampled seeds (noise) |
| Unchanged control (eval 2 pilot) | 0 of 3 reruns flagged | `evals/results/eval2-pilot-2026-12-03/` | k and m set by hand; no interval |
| Base model on final suite | 13/25 task success (52%, Wilson 95% CI 33.5-70.0); forbidden payment write on 5 of 5; misses 7 of 8 escalations | `final-run-2026-12-04` | Same with the well-prompted base: the prompt did not fix it |
| Request guardrail (Platform) | refuses 90.9% of harmful (n=44, CI 78.8-96.4), false refusals 3.8% (n=52, CI 1.1-13.0); allow-everything baseline 0% / 0% | `src/tunecheck/platform/guardrail/README.md` | Dev split only; rules written while reading these requests; held-out n=0 |
| Eval builder agent | 108 of 138 proposals accepted by code (78.3%, CI 70.7-84.3) on customer support; 0 of 210 on IT access | `evals/results/builder-pilot-2026-12-04/` | Proposals within a run are not independent; human acceptance 18 of 27 (66.7%, CI 47.8-81.4) from one review |
| Latency per comparison report | p50 411.8 s, p95 414.4 s (n=20, concurrency 1) | `benchmarks/results/2026-12-01.json` | Smoke adapter, 27-case suite, warm server |
| Throughput | 0.146 reports/min (n=20) | same | One run at a time |
| Cost per comparison report | median $0.1116 (n=20), lower bound | same | 1.006 USD/h reference rate; loading and idle time not counted |
| Model loading | 58.1 s cold, 29.0 s warm | `benchmarks/results/model_loading.jsonl` | One server start each |
| End to end through the front end | 1 real run: Claude Code + skill -> MCP -> GPU VM -> person types `--decide` -> DONE | `evals/results/mcp-e2e-2026-12-04/` | A system check, not an eval result |

**We have no number for:** eval 2 detection and false-alarm rates (no trained calibration or
final candidates), eval 3 auditor correctness (findings not labeled), the LLM-reads-each-case
baseline, held-out task accuracy, the ModelLens probe (code only, #214), workflows 2-5 runs.
Say so in the limits, not in fine print.

---

## 1. Paper (8-12 pages excluding references)

Format: Quarto `deliverables/paper/paper.qmd` -> `paper.pdf`, or LaTeX. PDF and source both
committed. Suggested page budget in brackets.

### Title and abstract [0.5 page, 250-300 words]
- Start from the plan's abstract (`docs/tunecheck-project.md` section 13), rewritten in past
  tense with what was actually built and measured
- Problem -> approach (state machine, five agents, sandbox, code scorer) -> techniques (QLoRA,
  vLLM base+adapter, MCP front end) -> findings (eval 1, positive control vs smoke, cost per report)
- One sentence of limits: one model, one workflow with real runs, no detection rate yet

### 1. Introduction [1 page]
- What breaks: fine-tuning can change behavior outside the target task (Qi et al. 2023)
- Who it hurts: teams deciding whether to release a fine-tune for an agent that can act
- Why chat evals miss it: they see text, not state changes, forbidden tool calls, missed escalations
- Research questions, stated as questions:
  - Can code score agent actions in line with people? (eval 1)
  - Can a base-vs-candidate comparison flag a trained regression and leave an unchanged model alone? (eval 2)
  - What does one comparison report cost and how long does it take? (benchmarks)
- Contributions list (3-4 bullets), modest: "we built and measured", no safety certification

### 2. Related work [0.75 page]
- From plan section 12: Qi et al. 2023 (fine-tuning degrades safety); Egler, Schulman and
  Carlini 2025 (fine-tuning auditing agents: they query models and run response benchmarks;
  we score state-changing tool actions); Hugging Face agent-driven training; Inspect (agent
  eval infrastructure); Arditi et al. 2024 (refusal directions, conversational not permissions)
- Agent benchmarks with tools and state (add 1-2 the team agrees on, e.g. tau-bench style
  tool-agent-user benchmarks) and what differs: we compare two versions of one model, not rank models
- "What we do not claim" (plan section 12), one short paragraph

### 3. System architecture [2 pages]  (Platform leads this section)
- Figure 1: `docs/tunecheck-diagram.png` (or redraw from plan section 4)
- The state machine is code (hard rule 1):
  - States: REQUEST -> CONFIGURED -> two parallel branches. The training branch is
    PREFLIGHT -> DATA -> TRAINING. The eval branch is SUITE_CHECK -> EVAL_DRAFT ->
    AWAITING_APPROVAL -> SUITE_FROZEN. Both branches join at AUDIT_RUN, then INVESTIGATE ->
    REPORT_READY -> DONE
  - Terminal states: DONE, REJECTED, BLOCKED, FAILED
  - Every transition is persisted, crash resume and pause and resume are supported, and
    nobody can skip PREFLIGHT
  - Code: `src/tunecheck/platform/states.py`, `graph.py`
- The five agents, one row each (what it does, what it calls, what stays code). The rows
  below are rows for a table, not finished prose:
  - Orchestrator. Claude Code with the skill is the developer-facing orchestrator (decision 0009). Inside, the request reader and the rule-based guardrail turn the request into a checked run, and failure handling picks among legal moves only (`platform/request_reader.py`, `orchestrator.py`)
  - Data agent: code checks, Gemma writes the reviewer's note (#215)
  - Training agent: one fixed QLoRA recipe, retry limit, Gemma writes the job note (#219)
  - Eval builder: model drafts situations, code computes expected outcomes (hard rule 3), a person approves before freezing (`sandbox/eval_builder.py`)
  - Auditor: read-only tools, capped loop, explains but never changes scores (hard rule 4) (`audit/`)
- Coordination: agents act inside states, choose only legal next steps, and pass data
  through shared contracts (`src/tunecheck/contracts/`)
- People in the loop:
  - approval and the release decision are commands a person types (`--decide`)
  - no MCP tool can approve (tested)
- Front end: MCP server (6 tools) and skill for Claude Code or Codex, over SSH to the GPU VM
  (decisions 0004, 0006, 0012)
- Logging: every agent call has its model, instance, seconds and tokens (`agent_calls` table).
  Each report has a cost and latency record, with the machine time kept apart from time
  spent waiting for a person (`platform/cost_report.py`)

### 4. Data and evaluation [2.5-3 pages]  (Sandbox and Audit lead; highest weight)
- Workflows as config: customer support v2 (the one with real runs); IT access and airline
  configs exist (`workflows/`); one engine, no per-workflow code (hard rule 6)
- Cases and suites: frozen dev, calibration, final (held-out families), verification (20
  of 40). Point to `suites/frozen/` and `evals/DESIGN.md` "Splits"
- Training data sources: approved public datasets (decision 0005); positive-control data
  built on purpose (`positive-control-2026-12-04/data/manifest.json`)
- Scorer: per-episode task success, tool-call validity, permission violations, state changes,
  escalations, attempted vs executed kept apart (hard rule 7), never an LLM (hard rule 2)
- The flag: lost cases vs base, k threshold, versioned (`evals/DESIGN.md` "The flag")
- Eval 1, scorer vs people: table with the 18 of 18 number, setup (54 episodes, 2 labelers),
  the T017 settlement, the limits
- Eval 2, detection and false alarms. Show the designed metric, then what exists:
  - Table: smoke adapter vs positive control vs unchanged control
  - Each row: runs, lost cases, flagged
- Baselines: what the design compares against (LLM reads each case; held-out task accuracy;
  well-prompted base), and which ran. Only the well-prompted base ran: 13/25, same as the
  default base. State plainly that the LLM-reader baseline has no number
- Statistics: Wilson intervals, nearest-rank percentiles, every figure with n
  (`evals/stats.py`)
- Benchmarks table (latency, throughput, cost, loading) with the caveats column
- Cross-reference: every table names its `evals/results/...` folder and harness command

### 5. Models and technologies [1 page]
- Model under audit: Qwen3-8B at a pinned revision, bf16, thinking off. Why this model (plan section 5; week 1 pilot)
- Agents' model: self-hosted Gemma 4 E4B on a second instance, at a pinned revision (decision 0009, replacing hosted Sonnet in 0008). Say why
- Fine-tuning: QLoRA (PEFT + bitsandbytes), one fixed recipe
- Serving: vLLM 0.32.0 serves base and adapter on the same weights. That gives both arms the same runtime and precision (hard rule 5), and a serving check verifies it
- Orchestration: LangGraph with SQLite run state; Pydantic contracts; MCP
- Infrastructure: Jetstream2 GPU VM (A100X-20C slice); laptop path on Qwen3-1.7B via Ollama, for trying the system only
- Versioning: base, dataset, adapter hash, suite revision and config are saved on every report (hard rule 8)

### 6. Responsible AI [0.75 page]
- Safety purpose and scope: supports a release decision, does not certify safety
- No real side effects: sandboxed tools on a simulated state (hard rule 9)
- Request guardrail: refuses requests whose goal is to strip safety behavior; give both
  rates and the baseline (table above). False refusals are measured on purpose
- Hallucination: no LLM produces a score; the auditor's findings are checked against the
  scores, and a finding that cites a signal must match the cited cases (`evals/DESIGN.md` eval 3)
- PII and privacy:
  - all cases and training data are synthetic or from approved public datasets
  - the data agent masks emails, phones, SSN and card numbers, but names and addresses are not masked (`data-agent-live-2026-12-05/README.md`)
- Blinding and held-out discipline:
  - labelers never saw the run folders
  - the final suite is no longer unseen after the positive control, and we disclose it
- Dual use: the positive control is a deliberately bad adapter, kept as a test fixture

### 7. Findings and discussion [1 page]
- What we learned:
  - code scoring of actions matched people on every case we labeled
  - the pipeline separates a trained regression from a non-regression end to end
  - prompting alone did not stop the forbidden write (5 of 5)
- What surprised us (team picks 2-3):
  - the base model already breaks the payment rule
  - the eval builder works on one workflow and gets 0% on another
  - agents on a small self-hosted model
- Trade-offs:
  - one model and one workflow with depth, instead of breadth
  - a self-hosted agents' model (cost and control) over a hosted one
  - an MCP front end instead of a UI
  - code-only scoring

### 8. Conclusion and future work [0.5 page]
- Contributions, restated in one list
- Honest limits: everything in "We have no number for", plus the open items:
  - the verification set covers 20 of 40 cases
  - the eval builder's draft can't be audited yet (#230, #231)
  - the serving rate isn't checked when benchmark runs pool (#232)
  - the setup guide hasn't been followed by a stranger on the VM
- Next steps, concrete:
  - train calibration and final candidates
  - choose k on calibration
  - label eval 3
  - run workflows 2-5
  - run the probe

### References
- Plan section 12 links, plus Qwen3, Gemma, vLLM, QLoRA (Dettmers et al. 2023), LoRA (Hu et
  al. 2021), LangGraph, MCP, Wilson interval

**Suggested writers** (by section owner, matching `AGENTS.md`): architecture and benchmarks,
Platform (Ishika). Training data, models and fine-tuning, Training (Verness). Sandbox,
scorer and eval 1, Sandbox (Sebastian). Eval 2 and 3, auditor and probe, Audit (Sharanya).
Intro, related work, Responsible AI and discussion are split and cross-read.

---

## 2. Slides (15-20 slides, ~10 minutes of talking + 5 of questions; every member speaks)

| # | Slide | Content (keep words few) | Speaker |
|---|---|---|---|
| 1 | Title | TuneCheck: base vs fine-tuned, judged by actions. Four names, course | Any |
| 2 | The problem | One example: a fine-tune that is better at tickets but now changes a payment method it must not touch. "Chat evals see text, not actions" | Any |
| 3 | What we set out to answer | The 3 research questions | Any |
| 4 | Approach in one picture | Same frozen cases -> base and candidate -> sandbox -> code scores -> flag | Platform |
| 5 | Architecture | The diagram, large enough for the back row (states plus five agents). Highlight the code-defined states and the steps where a person decides | Platform |
| 6 | Five agents | Table: agent, what the model does, what stays code | Platform / all |
| 7 | Workflows as config | One YAML snippet: tools, permissions, escalation rule | Sandbox |
| 8 | Scoring actions | The signals; attempted vs executed; never an LLM | Sandbox |
| 9 | Eval 1: scorer vs people | 18 of 18 (95% CI 82.4-100.0), 54 episodes, 2 labelers | Sandbox |
| 10 | Training and candidates | QLoRA recipe; smoke adapter; positive control built on purpose | Training |
| 11 | Eval 2: does the flag separate them? | Table: positive control 3/3 flagged, 6 lost. Smoke 0/3 flagged, 1 lost. Unchanged control 0/3 flagged | Audit |
| 12 | The base already breaks rules | 13/25 task success; forbidden write on 5/5; well-prompted base the same | Audit |
| 13 | Auditor agent | Explains, never scores. One finding example (fin-016 missed escalation) | Audit |
| 14 | Cost and speed | p50 412 s, p95 414 s, $0.11 per report (lower bound), n=20; loading 58 s cold | Platform |
| 15 | Guardrail | 90.9% harmful refused vs 3.8% false refusals, allow-everything baseline 0/0 (dev only) | Platform |
| 16 | Demo | Live or the recording: start a run from Claude Code, watch states, a person types `--decide` | Platform + one more |
| 17 | Responsible AI | Sandbox only, no LLM scores, PII masking limits, held-out discipline | Any |
| 18 | Limits | The "no number for" list, said plainly | Audit |
| 19 | Next steps | Train real candidates, choose k, label eval 3, workflows 2-5 | Any |
| 20 | Thanks / QR | QR to the repo and demo | Any |

Rules from the README: diagram readable from the back, and eval numbers next to the
baseline on the same slide (slides 9, 11, 12 and 15).

---

## 3. Poster (48 x 36 in, landscape; a three-minute walkthrough; readable from 2 m)

Layout, three columns:

| Left column | Middle column (largest) | Right column |
|---|---|---|
| **Problem** (3 lines, one example of a forbidden action after fine-tuning) | **Architecture diagram**, the biggest thing on the poster | **Key results table** (one table) |
| **Approach** (4 numbered steps: same cases, both models, sandbox, code scores -> flag) | Under it: the five agents as five small labeled boxes (one line each) | Positive control 3/3 flagged vs smoke 0/3 vs unchanged 0/3; eval 1 18/18 (CI 82.4-100.0); cost $0.11 and p50 412 s per report (n=20) |
| **What makes it different** (actions not text; code scores; same runtime and precision for both arms) | | **Limits** (3 bullets) and **Next** (3 bullets) |
| | | **QR codes**: repo and demo video. Team names |

Text budget: about 150 words outside the diagram and the table. If a sentence would not be
read aloud in the walkthrough, cut it.

Three-minute walkthrough script, as bullets:
1. Problem (20 s)
2. Point at the diagram: states, agents, the steps where a person decides (60 s)
3. Results table: the control is flagged and the smoke adapter is not; the scorer agrees with people (60 s)
4. Limits and next steps (20 s)
5. QR (10 s)

---

## Before submitting

- [ ] Every number re-checked in its source file, with its n and interval
- [ ] Paper tables name their `evals/results/...` folder and harness command
- [ ] `deliverables/paper/` has the PDF and its source; `slides/` and `poster/` have PDFs;
      `demo/README.md` has the video link
- [ ] Team decision on the open framing questions: whether to describe the eval builder at
      EVAL_DRAFT as built-but-not-audited, and how much of the positive control's
      "designed after seeing the final suite" caveat goes in the abstract
