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

**The latency number is `machine_s`** (cost report version 4, issue #134).
`end_to_end_s` runs from a run's first move to its last, so it also counts the
hours a run can sit at `AWAITING_APPROVAL`, `NEEDS_REVIEW` or `REPORT_READY`.
`person_wait_s` is the part of it when every branch waited for a person and the
platform had no work, and `machine_s` is `end_to_end_s` minus `person_wait_s`.
Training that runs while the suite waits for approval stays in `machine_s`. Print
one with `uv run python -m tunecheck.main --cost-report RUN_ID`.

Quote only `machine_s` as latency. `latency_p50_s` and `latency_p95_s` in
`evals/harness.py` time the scorer's replay of one recorded item, not a model, so
they say nothing about model speed.

What the dollar fields mean (decision 0009): `hosted_api_usd` is hosted API
charges a TuneCheck agent reports, expected to be 0 because the agents run on a
self-hosted model. The coding agent the person drives (Claude Code or Codex) runs
on their own subscription and is not counted. `gpu_usd` is seconds of model
requests times the instance's hourly rate, so it leaves out model loading and
idle time and is a lower bound on what the instances cost. Each report carries
these sentences in its `spend_meaning` field.

No latency, throughput or cost numbers are recorded here yet: none have been
measured on real models.

## Setup and model loading

A run cannot see this time: vLLM loads the base model and adapter before the run
starts, and the run's `setup_and_model_loading_s` stays `None` ("not measured in
this run", never 0). Measure it here once per server start instead, cold (weights
not in the page cache) and warm, from launching the server to its first successful
`/v1/models` response. Not measured yet.

| Server | Model and precision | Hardware | Cold or warm | Seconds to ready | n | Date |
|---|---|---|---|---|---|---|
| | | | | | | |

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
