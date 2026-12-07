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

The numbers recorded here were measured on December 1, 2026 on the real model, with
**the smoke adapter** as the candidate (`Verness/tunecheck-qlora-smoke`, 4 training
steps). They say how long a comparison takes and what it costs. They are not audit
results and say nothing about any fine-tune.

## Setup and model loading

A run cannot see this time: vLLM loads the base model and adapter before the run
starts, and the run's `setup_and_model_loading_s` stays `None` ("not measured in
this run", never 0). Measure it here once per server start instead, cold (weights
not in the page cache) and warm, from launching the server to its first successful
`/v1/models` response, with `python -m benchmarks.model_loading` (it launches the server,
times it, and appends to `results/model_loading.jsonl`, which holds the exact commands).

| Server | Model and precision | Hardware | Cold or warm | Seconds to ready | n | Date |
|---|---|---|---|---|---|---|
| vllm | Qwen3-8B bf16 + smoke adapter, vllm-0.32.0 | Jetstream2 g3.large (GRID A100X-20C) | cold | 58.1 | 1 | 2026-12-01 |
| vllm | Qwen3-8B bf16 + smoke adapter, vllm-0.32.0 | Jetstream2 g3.large (GRID A100X-20C) | warm | 29.0 | 1 | 2026-12-01 |

Cold: page cache dropped just before the launch, a few minutes after a reboot. Warm:
started again right after stopping the server that had run the batch below. Each is one
measurement.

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
  kind, configured model, max_steps, max_tokens), and from version 8 the agents' `instance`
  and `gpu_usd_per_hour` (#193): runs whose agents ran on another instance or were priced
  at another rate are refused too. A record without it, from version 5 or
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
  added `agent_calls` and measures `machine_s` as 5 does, so 5 and 6 pool. Versions 7
  and 8 also measure it as 5 does.
  p50 and p95 are nearest-rank, with the n behind them.
- **Throughput** is reports per minute of machine time, for runs made one at a time.
  Above `--concurrency 1`, throughput and dollars are not computed: overlapping runs need
  wall-clock timing, and each run is billed the whole GPU for shared seconds.
- **Cost** is the comparison's dollars and tokens. A report whose GPU cost is partly
  unknown is left out of both and counted, never read as a cost: AUDIT_RUN or INVESTIGATE
  (and from version 7 PREFLIGHT) reported no usage (set `gpu_usd_per_hour` in `serving` and, with an `agents` block, in
  `agents`), or an agent call went unpriced. GPU dollars are always a lower bound: model loading and idle time are left out.
  Version 7 dollars include preflight's episodes and older ones do not, so they are never
  pooled: in a batch that mixes them, only the runs from version 7 on give dollars and
  tokens, and the older runs are named in `older_cost_rule`. All of them still count for time.
  A model-backed auditor's seconds are priced at the agents' rate, which the cost report
  saves only from version 8. Before that, two such runs may have used different rates, so
  their dollars and tokens are left out and named in `agents_rate_not_recorded`; they still
  count for time. So are a version 8 run's when its `agents` block left the rate unset. A
  batch that mixes model-backed runs from before and after version 8 is refused outright,
  time included: the older runs never saved the instance or rate, so they cannot be shown to
  be one setup with the newer ones. Summarize the newer runs on their own. A fake-auditor
  run prices no agent seconds and keeps its dollars. The serving GPU rate, which prices
  PREFLIGHT and AUDIT_RUN, is not checked yet: state it in `--label`.
- **Who drafted the suite is part of the setup** (cost report version 9, `eval_builder`:
  kind, model, target_cases, max_steps, max_tokens, instance, gpu_usd_per_hour). With the eval builder, EVAL_DRAFT's
  agent seconds are in the comparison's dollars, and unknown EVAL_DRAFT spend makes the cost
  unknown. Benchmark batches use a frozen suite, so EVAL_DRAFT does not run and every field
  is None.

The row has one cell per column, date included. Commit the JSON from `--out` in
`results/` with the row: it lists every run that counted, with its values.

## What to record

Put raw runs in `results/` and the summary in this file.

| Config | Concurrency | p50 | p95 | Throughput | Cost/task | Date |
|---|---|---|---|---|---|---|
| SMOKE ADAPTER (not an audit result): Qwen3-8B bf16 base vs smoke adapter, vllm-0.32.0, Jetstream2 g3.large, 27-case frozen suite, warm server, 1.006 USD/h reference rate | 1 | 411.85 s (n=20) | 414.45 s (n=20) | 0.15 reports/min (n=20) | $0.1116 median (n=20), lower bound; 158444 tokens median (n=20) | 2026-12-01 |
| v3 ben1 adapter (rank 16; calibration suite, not an audit result): Qwen3-8B bf16 base vs `Verness/tunecheck-v3-ben1`, vllm-0.32.0, Jetstream2 g3.large, 25-case frozen calibration suite, warm server, fake auditor, 1.006 USD/h reference rate | 1 | 339.93 s (n=20) | 341.80 s (n=20) | 0.18 reports/min (n=20) | $0.0942 median (n=20), lower bound; 152027 tokens median (n=20) | 2026-12-07 |

Record enough of the config to re-run it: model and version, quantization, hardware,
prompt-cache state, and whether the run was warm or cold.

### The 2026-12-01 batch

| Setting | Value |
|---|---|
| Code | `af31b76` |
| Base | `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`, bf16, no quantization, thinking off |
| Candidate | `Verness/tunecheck-qlora-smoke` at `afff4af9c29ee20a1ff99cd959fcfd25e3b4c5ca`, served unmerged from `~/adapter-afff4af` |
| Server | vLLM 0.32.0, `--max-model-len 1536 --gpu-memory-utilization 0.88 --enforce-eager`, LoRA rank 8; full command in `results/model_loading.jsonl` |
| Hardware | Jetstream2 `g3.large`: GRID A100X-20C, 20 GB GPU memory |
| Suite | Frozen `customer_support_v2@2920d22dbeae`, 27 dev cases, greedy decoding, one pass |
| Run file | `results/2026-12-01-run.json` (`flag_k` 2 is the development value; no flag result is reported) |
| Auditor | Fake: no agents' model, so no auditor time or tokens are included |
| Cache state | Warm server. One try run came first, and vLLM's prefix cache (on by default) was left as it was |
| Command | `benchmarks.run_batch --count 20 --max-batch-usd 3`; `results/2026-12-01.json` lists all 20 runs. All 20 reached `REPORT_READY`, with 0 model error episodes |

What to know before quoting the row:

- **Latency** is the whole run's machine time, preflight included (median 11.1 s of it),
  model loading excluded. p95 is nearest-rank: the 19th of 20.
- **The dollar rate is a reference, not a bill.** Jetstream2 charges service units, not
  dollars: `g3.large` costs [32 SUs per hour](https://docs.jetstream-cloud.org/general/vmsizes/).
  $1.006 per hour is the on-demand price of an
  [AWS g5.xlarge](https://instances.vantage.sh/aws/ec2/g5.xlarge?region=us-east-1) (one
  24 GB A10G, us-east-1, read on 2026-12-01), a different GPU, used only to put a price on
  the time. Dollars scale linearly with the rate.
- **Cost per report** in the row counts audit episode time only. Charging the whole
  machine time instead gives 3.7 SUs, or $0.115 at the reference rate (411.85 s).
- **The two arms did not take the same time:** median 150.5 s for the base and 248.9 s for
  the candidate on the same 27 cases and server. The cause was not investigated.
- **Repeats:** over 21 runs (the try run and the batch), the base arm made the same tool
  calls on all 27 cases every time. The candidate arm's tool calls differed between runs
  on 1 of 27 cases. The scores of both arms were the same in all 21 runs.

### The 2026-12-07 batch (the v3 adapter)

Same method as December 1, with the v3 ben1 adapter as the candidate. It replaces the smoke
numbers as the cost and latency figures to cite for the system; it says nothing about whether the
adapter is good. Files: `results/2026-12-07-v3/` (`summary.json`, the 20 runs' cost reports, a try run, the
run file, server command and logs; the run databases stay on the GPU VM).

| Setting | Value |
|---|---|
| Code | `9542f6d` (main after #245), clone on the GPU VM; cost report version 8 |
| Base | `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`, bf16, thinking off |
| Candidate | `Verness/tunecheck-v3-ben1@039a81defce2e81a383122a64f431a64b2625e7c`, served unmerged, LoRA rank 16 |
| Server | vLLM 0.32.0, `--max-model-len 1536 --gpu-memory-utilization 0.88 --enforce-eager --max-lora-rank 16`; `results/2026-12-07-v3/serve.sh` |
| Hardware | Jetstream2 `g3.large`: GRID A100X-20C |
| Suite | Frozen `customer_support_v2@b2a8f9cd680c` (calibration, 25 cases), greedy, one pass per run. The final suite was not used again (issue #241) |
| Auditor | Fake: no agents' model, so no auditor time or tokens are included (as on December 1) |
| Cache state | Warm server. One try run came first (341.78 s); prefix cache left on |
| Command | `benchmarks.run_batch --count 20 --max-batch-usd 5`; all 20 reached `REPORT_READY`, 0 model error episodes |

What to know before quoting the row:

- **Latency** is `machine_s`: median 339.93 s, p95 341.80 s (nearest-rank, 19th of 20), range 337.67 to
  342.11 s. Of that, `AUDIT_RUN` is a median 328.20 s and preflight 11.17 s. The spread is narrow (about 1%), because greedy decoding on one server repeats almost exactly.
- **Compared with December 1**: 411.85 s (smoke adapter, 27 cases) against 339.93 s here (v3, 25 cases).
  The suites and adapters differ, so this is not a speed-up of the system.
- **Cost** per report: median $0.0942 (lower bound, at the same $1.006/h reference rate as December 1, audit episode time plus preflight);
  152,027 tokens (145,929 in, 6,098 out). Charging the whole machine time instead gives
  339.93 s at 32 SUs/h, about 3.0 SUs.
- **Not included:** model loading (the server was ready in about 30 s from launch, warm, one unrecorded-by-the-timer reading from `driver.log`; the formal
  cold and warm figures remain the December 1 rows above), the model-backed auditor (Gemma), and idle time.
- **Throughput** 0.18 reports/min at concurrency 1.

## Cost accounting

Count every call the task makes, including the ones you forget: retries, the judge, any
sub-agents, and embedding calls. An agent that makes 25 calls at $0.01 is a $0.25 agent.

| Component | Calls per task | Input tokens | Output tokens | Cost |
|---|---|---|---|---|
| Preflight, 2 dev cases on the base | 8 | 5,613 | 254 | Not priced: preflight reports no spend (about 11 s of GPU time) |
| Audit, base arm, 27 episodes | 107 | 75,724 | 3,520 | $0.042 (150.5 s) |
| Audit, candidate arm, 27 episodes | 107 | 75,711 | 3,489 | $0.070 (248.9 s) |
| Auditor agent | 0 (fake) | 0 | 0 | Not run |
| LLM judge | 0 (not part of a report) | 0 | 0 | None |
| Priced total | 214 | 151,435 | 7,009 | $0.1116 |

Tokens and seconds are medians over the 20 runs. No hosted API was called.

If you self-host, cost is GPU-hours amortized over throughput, not zero. Say which
instance and what it costs per hour.
