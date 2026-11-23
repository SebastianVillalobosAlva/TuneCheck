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
`end_to_end_s`. `end_to_end_s` is the latency number. Print one with
`uv run python -m tunecheck.main --cost-report RUN_ID`. No latency, throughput or
cost numbers are recorded here yet: none have been measured on real models.

## Why percentiles

LLM latency is long-tailed, and an agent makes several calls per task, so the tails
compound. With five sequential calls at p90 each, the chance that at least one is slow
is about even. An average hides that.

Measure under realistic concurrency, not one sequential client. Tail latency gets worse
under load, which is the condition anyone using your system will be in.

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
