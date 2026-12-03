# Benchmark runs

Every run measured on the GPU VM, kept so a number can be traced and nothing is dropped.
Add a row for each new session; do not delete or overwrite earlier files.

All rows below used code `af31b76`, Qwen3-8B base against **the smoke adapter** on frozen
`customer_support_v2@2920d22dbeae`, with `2026-12-01-run.json`. None is an audit result.

| When (UTC) | What | Outcome | Status |
|---|---|---|---|
| 2026-12-01 06:02 | Cold load with the command `serve_command` prints | vLLM exited after 45.0 s: default GPU memory share 0.92 is more than is free. Nothing recorded | Superseded: could not start |
| 2026-12-01 06:04 | Cold load with `--gpu-memory-utilization 0.88` | 58.1 s, in `model_loading.jsonl` | Current |
| 2026-12-01 06:05 | Try run, 1 report (VM folder `runs/bench-2026-12-01-try`) | `REPORT_READY`, 416.81 s | Not in the table: the check before the batch |
| 2026-12-01 06:24 to 08:42 | Batch of 20 (VM folder `runs/bench-2026-12-01`) | 20 of 20 `REPORT_READY`, in `2026-12-01.json` | Current: the row in `../README.md` |
| 2026-12-01 11:06 | Warm load | 29.0 s, in `model_loading.jsonl` | Current |
| 2026-12-01 11:09 | One run through the MCP server over SSH (`runs/tunecheck.db`, run `a9540d8b67b047b7958895833fa4f783`) | `REPORT_READY`, 419.27 s | Not in the table: the setup check |

The run folders stay on the GPU VM under `~/tunecheck-main/`, with logs in
`~/bench-2026-12-01/`. They hold scored base-model episodes on the frozen suite, so
**anyone labeling eval 1 should not open them** before labels are locked.
