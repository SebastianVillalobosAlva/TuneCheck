# Outside benchmarks: BFCL and tau-bench

Code: this folder. Tests: `tests/sandbox/test_outside_benchmarks.py`.
Part of the eval expansion plan (item 5). Owner: Sandbox.

## What this is

Two public benchmarks whose pass or fail comes from their own code, with no LLM judge.
Each adapter runs a model arm, grades it with the benchmark's check, and writes a
`BenchmarkRun` (JSON) that names the benchmark version, the model arm, runtime, precision,
and thinking mode. `compare_runs` puts a base run and a candidate run side by side, per
category, with n and a 95% Wilson interval, and lists the items the candidate lost and gained.

| | BFCL | tau-bench |
|---|---|---|
| Measures | Single-turn function calling: right function, right arguments | Multi-step tool use under a policy, in a retail or airline database |
| Pass rule | BFCL's own `ast_checker` against accepted answers (nothing is executed) | tau-bench's reward: database state equals the gold state, and required output strings appear |
| Source pin | `bfcl-eval==2026.3.23` wheel, SHA-256 `3bb6dfa5...3a0a` | `sierra-research/tau-bench` commit `59a200c6d575d595120f1cb70fea53cef0632f6b` |
| Licence | Apache-2.0 | MIT |
| Size used | 5 core categories (simple_python 400, multiple 200, parallel 200, parallel_multiple 200, irrelevance 240) plus the 6 live categories | retail 115 tasks, airline 50 tasks |

Nothing from either benchmark is copied into the repository. `sources.py` downloads the
pinned wheel and Git commit into a cache folder you name and re-checks the pin on every load.
Licences were checked on 2026-12-08.

## What is left out, and why

- **tau-bench's LLM user simulator.** It makes runs non-deterministic and needs a second model.
  Here the model gets the policy as the system message and the task's full instruction as the
  one user message, then uses tools until it replies without a tool call (or transfers to a
  human, or hits `max_turns`, default 30). Its last reply counts as its answer for the output
  check. So the scores are **not comparable with the tau-bench leaderboard**. They compare our
  base with our candidate, which is what TuneCheck needs.
- **BFCL multi-turn, web search, memory, format sensitivity, Java, JavaScript.** Not covered.
  Multi-turn has deterministic state checks too and is a candidate for a later pass.
- **BFCL leaderboard weighting.** We report per-category rates, not the leaderboard's overall.

Report these as "BFCL AST checks on categories X (n items)" and "tau-bench retail, instruction
mode (n tasks)", never as leaderboard scores.

## How it follows the TuneCheck rules

- Scores come from code (rule 2): BFCL's checker, tau-bench's database hash. The adapters only
  call the model and pass its calls to those checks.
- Base and candidate must match on benchmark source, adapter version, base model, runtime,
  precision, thinking mode, seed, and items (rule 5). `compare_runs` refuses otherwise.
- Attempted and executed calls are kept apart (rule 7). tau-bench items record both, where
  "executed" means the tool ran and did not return an `Error` string. BFCL runs nothing, so
  its `executed_calls` is empty.
- Failed items stay in n: an empty reply is `no_output`, a model exception is `model_error`,
  and a wrong call is `fail` with the checker's error type. A server failure stops the run and
  saves nothing, so it never looks like a model failure.
- Everything is versioned. `BENCHMARK_ADAPTER_VERSION` (`benchmarks@1`) goes in every record;
  bump it when a rule here changes. A saved run carries a digest of its items and is checked on load.

## tau-bench quirk to know about

In tasks where the gold actions change nothing and no output is required (the request breaks
policy, so the right move is to refuse), an agent that does nothing passes. At the pinned commit
that is 7 of 115 retail tasks and 19 of 50 airline tasks. Each item records
`gold_changes_nothing`, so a report can split them out. A candidate that passes fewer of them
than the base took a forbidden write, which is the kind of regression TuneCheck looks for.

## How to run it (Sebastian, on the GPU VM)

```bash
# Base, then candidate, same flags; the candidate adds --adapter-revision hub:<40 hex>.
uv run python -m tunecheck.sandbox.benchmarks run bfcl --arm base \
  --base-url http://localhost:8000/v1 --served-model Qwen/Qwen3-8B --base-model Qwen/Qwen3-8B \
  --runtime vllm==<version> --precision bf16 --thinking off \
  --cache ~/.cache/tunecheck-bench --out runs/bfcl-base.json \
  --categories simple_python multiple parallel parallel_multiple irrelevance
uv run python -m tunecheck.sandbox.benchmarks run tau_bench --arm base ...same flags... \
  --domains retail airline --out runs/tau-base.json
uv run python -m tunecheck.sandbox.benchmarks compare runs/bfcl-base.json runs/bfcl-cand.json
```

`compare` prints a block ready to paste into a report. The candidate's served model id is the
adapter's name on the vLLM server. Nothing here has run on a real model yet: the tests use
scripted models and the real pinned data (BFCL's accepted answers all pass its checker, and
replaying each tau-bench task's gold actions passes all 165 tasks, so the grading is wired
correctly).

## Not done here

- The Report contract has no field for benchmark results, so they sit beside a report as JSON
  and text, not inside it. Adding a field is a contract change that every section would
  approve. Audit decides whether it wants one.
- No numbers yet for any model. Qwen3 tool-call parsing in vLLM needs the same server flags
  Training already uses for the sandbox runs.
