# Benchmarks

`evals/` answers "is the output any good?". This directory answers "how fast and how
expensive?". Both are required deliverables.

Three numbers, measured on your real system, not estimated:

| Number | How to report it |
|---|---|
| **Latency** | p50 and p95, at a stated concurrency. Never a bare average |
| **Throughput** | Tasks or requests per minute, at the same concurrency |
| **Cost per task** | Dollars for one unit of work, with the token counts behind it |

## Pick your unit of work

Cost per token cannot be compared across systems, so report cost per task instead.
Define your unit and use it everywhere: one report generated, one question answered,
one document processed.

State it here: one comparison report: base vs candidate on one workflow's frozen suite.

Every run saves `cost_and_latency.json` in its run folder, beside the report, with
elapsed time, hosted API and GPU cost, and tokens. Training is reported on its own
and never added to the comparison. Each `elapsed_s` is handler seconds added up
across both parallel branches (training and eval), so a sum can exceed
`end_to_end_s`.

**The latency number is `machine_s`** (cost report version 4 or later, issue #134).
`end_to_end_s` runs from a run's first move to its last, so it also counts the
hours a run can sit at `AWAITING_APPROVAL`, `NEEDS_REVIEW` or `REPORT_READY`.
`person_wait_s` is the part of it when every branch waited for a person and the
platform had no work, and `machine_s` is `end_to_end_s` minus `person_wait_s`.
Training that runs while the suite waits for approval stays in `machine_s`. Print
one with `uv run python -m tunecheck.main --cost-report RUN_ID`.

Quote only `machine_s` as latency. `scoring_latency_p50_s` and `scoring_latency_p95_s` in
`evals/harness.py` time the scorer's replay of one recorded item, not a model, so
they say nothing about model speed.

What the dollar fields cover is saved with each report, in its `spend_meaning`
field (`SPEND_MEANING` in `src/tunecheck/platform/cost_report.py`); read it there
rather than here, since it changes when a handler starts reporting new spend. In
short, today: `gpu_usd` is PREFLIGHT's and AUDIT_RUN's episode seconds at the GPU's
hourly rate (PREFLIGHT from cost report version 7) plus, with an `agents` block, the auditor agent's call seconds at INVESTIGATE at the agents
instance's rate. It is a lower bound, and unknown if a rate is not set. `hosted_api_usd`
is always 0. Comparison tokens include the auditor agent's tokens.

No latency, throughput or cost numbers are recorded here yet: none have been
measured on real models.

## Setup and model loading

A run cannot see this time: vLLM loads the base model and adapter before the run
starts, and the run's `setup_and_model_loading_s` stays `None` ("not measured in
this run", never 0). Measure it here once per server start instead, cold (weights
not in the page cache) and warm, from launching the server to its first successful
`/v1/models` response, with `python -m benchmarks.model_loading` (it launches the server,
times it, and appends to `results/model_loading.jsonl`). Not measured yet.

| Server | Model and precision | Hardware | Cold or warm | Seconds to ready | n | Date |
|---|---|---|---|---|---|---|
| | | | | | | |

## Why percentiles

LLM latency is long-tailed, and an agent makes several calls per task, so the tails
compound. With five sequential calls at p90 each, the chance that at least one is slow
is about even. An average hides that.

Measure under realistic concurrency, not one sequential client. Tail latency gets worse
under load, which is the condition anyone using your system will be in.

## Producing the numbers

`python -m benchmarks.run_batch` runs a batch into a new folder, one run at a time, and
prints the row; `deploy/README.md` ("Benchmark day, in order") has the whole session on the
VM. By hand, run each batch into its own folder, one at a time, then summarize that folder
into one row of the table below:

```bash
uv run python -m tunecheck.main --db runs/bench-2026-12-01/tunecheck.db --served-run run.json --task "..."
uv run python -m benchmarks.summarize --runs-dir runs/bench-2026-12-01 \
    --label "Qwen3-8B bf16, vllm-0.32.0, g3.large" --out benchmarks/results/2026-12-01.json
```

- **One batch, one setup.** `--runs-dir` has no default: name the batch's folder. Runs
  whose model, base revision, config, suite, state machine version or auditor differ are
  refused.
- **The auditor is part of the setup.** A fake-auditor run and a model-backed one do
  different work at INVESTIGATE, as do model-backed runs with another model or caps, so
  they are never pooled. The cost report saves the auditor from version 6 (`auditor`:
  kind, configured model, max_steps, max_tokens). A record without it, from version 5 or
  older or from a run that never saved it, is left out and counted with that reason.
  So in practice no version 5 record reaches a figure, even though 5 and 6 measure
  `machine_s` alike.
- **What counts:** runs that produced a report, of one comparability kind (imported
  adapters, or with `--training` trained candidates). Fake runs only with
  `--include-fake`, which summarizes fake runs alone and marks the row FAKE.
- **Latency** is `machine_s`, which needs cost report version 4 or later (#151). A record without
  it is left out of the time figures and named, never replaced by `end_to_end_s`.
  Version 5 (#166) counts a person's-step handler as machine time, where 4 counted it
  as waiting, so a batch with `machine_s` from both versions is refused. Version 6
  added `agent_calls` and measures `machine_s` as 5 does, so 5 and 6 pool. Version 7
  also measures it as 5 does.
  p50 and p95 are nearest-rank, with the n behind them.
- **Throughput** is reports per minute of machine time, for runs made one at a time.
  Above `--concurrency 1`, throughput and dollars are not computed: overlapping runs need
  wall-clock timing, and each run is billed the whole GPU for shared seconds.
- **Cost** is the comparison's dollars and tokens. A report whose GPU cost is partly
  unknown is left out of both and counted, never read as a cost: AUDIT_RUN or INVESTIGATE
  (and from version 7 PREFLIGHT) reported no usage (set `gpu_usd_per_hour` in `serving` and, with an `agents` block, in
  `agents`), or an agent call went unpriced. GPU dollars are always a lower bound: model loading and idle time are left out.
  Version 7 dollars include preflight's episodes and older ones do not, so they are never
  pooled: in a batch that mixes them, only version 7 runs give dollars and tokens, and the
  older runs are named in `older_cost_rule`. All of them still count for time.

The row has one cell per column, date included. Commit the JSON from `--out` in
`results/` with the row: it lists every run that counted, with its values.

## What to record

Put raw runs in `results/` and the summary in this file.

| Config | Concurrency | p50 | p95 | Throughput | Cost/task | Date |
|---|---|---|---|---|---|---|
| | | | | | | |

Record enough of the config to re-run it: model and version, quantization, hardware,
prompt-cache state, and whether the run was warm or cold.

## Cost accounting

Count every call the task makes, including the ones you forget: retries, the judge, any
sub-agents, and embedding calls. An agent that makes 25 calls at $0.01 is a $0.25 agent.

| Component | Calls per task | Input tokens | Output tokens | Cost |
|---|---|---|---|---|
| | | | | |

If you self-host, cost is GPU-hours amortized over throughput, not zero. Say which
instance and what it costs per hour.
