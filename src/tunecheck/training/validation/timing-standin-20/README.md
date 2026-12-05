# Timing one QLoRA job: 20-record stand-in, December 5, 2026

This is runbook steps 1 and 2 (`src/tunecheck/training/timing-runbook.md`, from #185).
The stand-in is **not a candidate**. Its adapter is not audited, served or reported, and
it stays on the VM. Only the timing goes in the paper.

## What ran

| Item | Value |
|---|---|
| Date | 2026-12-05, job 19:23:15 to 19:24:17 UTC |
| Machine | Jetstream2 `tunecheck-agents`, GRID A100X-20C (20,480 MiB) |
| Code | `1efd1534d400` (main after #214) |
| Base model | `Qwen/Qwen3-8B` at `b968826d9c46` |
| Recipe | `qlora_checked_v2+tools:be3a90a4829e`, 2,048-token limit, thinking off |
| Data | `standin_version` 1, seed 0, 20 records, 4 assistant turns each, 0 redrawn, data check pass |

The training VM (`tunecheck-training-gpu`, g3.large) could not be unshelved from Dec 4
to Dec 5 for lack of capacity. The agents VM has the same 20 GB A100 slice. Its Gemma
server was stopped for the run (3 min 10 s, with 0 requests in flight) and restarted.

## Results

| Measure | Value |
|---|---|
| Training time | 52.0 s for 20 optimizer steps, 2.60 s per record |
| Wall time, including model load | about 62 s |
| Estimated cost | $0.0145 at the $1.006/h reference rate (`benchmarks/README.md`) |
| Message length | mean 2,266 characters per record (range 2,219 to 2,309) |
| Tokens per training sequence | turn 1: 609; turn 2: median 766 (754 to 777); turn 3: median 911 (884 to 934); turn 4: median 938 (914 to 961) |
| Longest sequence | 961 tokens, under the 2,048 limit; no record refused |
| Peak GPU memory | not recorded: `training-result.json` has no field for it |

Each step is one record: `checked_qlora` runs every assistant turn of the record
(4 sequences) and takes one optimizer step. The job does not log token counts. They
were recomputed on CPU after the run with the job's own render functions and the
pinned tokenizer, over all 80 sequences.

## Scaling to 1,000 records (estimate, not measured)

At 2.60 s per record, 1,000 records of this length would take about 2,600 s (43 min)
of training, about $0.73 at the reference rate. This assumes time grows linearly with
records and leaves out model load and checkpoint writes. It rests on one run (n=1) of
20 records. The 1,000-record run (runbook step 3) was not done.

Jetstream2 charges service units, not dollars; the dollar figure is a reference.
