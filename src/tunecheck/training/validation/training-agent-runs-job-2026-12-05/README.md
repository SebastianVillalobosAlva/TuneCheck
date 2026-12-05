# Training agent runs a real QLoRA job (2026-12-05)

One live run of `run_and_explain` (`TRAINING_AGENT_VERSION` 3) at `0a1ef21` on
`tunecheck-agents` (one A100X-20C, 20 GB). Gemma (`google/gemma-4-E4B-it@4ecc2ba63bca`,
bf16, vLLM) chose the tool calls. `checked_qlora` trained Qwen3-8B (`b968826d9c46`) on the
20-record stand-in dataset in a new job folder, `agent-20`. Files are kept as written;
`run-info.txt` has the command environment and times.

| | Value |
|---|---|
| Tool calls | read_job, start_training, read_job, submit_note (4 of 10 steps), no errors |
| Tokens | 3,086 in / 104 out |
| Training (from `training-result.json`) | data check pass, 20 of 20 steps, 1 attempt, 49.1 s, adapter `sha256:507e2525e71a` |
| Attempt as the agent saw it (`training_runs`) | exit 0, 157.0 s including Gemma's stop and restart, status after: done |
| Gemma down | 22:24:42 to 22:27:12 UTC, about 2 min 35 s, restarted by the resume command |
| Exit code | 0 |

## What this shows and does not

- The training agent calls a model and that model started a real QLoRA job through a tool:
  n=1. One run says nothing about how often it decides well.
- The job's outcome fields (done, 20 steps, adapter hash) come from code, not the model.
- The note's `questions_for_human` again holds a statement, not a question.
- No retry was exercised live: the attempt succeeded. Retries and refusals are covered only
  by the tests with the fake trainer.
- `--gpu-hourly-usd` was not passed, so `estimated_training_cost_usd` is null.
- The adapter was trained on synthetic stand-in data and is not a regression candidate.
