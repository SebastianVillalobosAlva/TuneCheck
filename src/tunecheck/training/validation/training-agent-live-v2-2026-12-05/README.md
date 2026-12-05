# Training agent, repeated live runs at version 2 (2026-12-05, #223)

Six runs of `tunecheck.training.training_agent` against the agents' model on
`tunecheck-agents`: 3 repeats on each of two job states. They were made by
`../run_training_agent_repeats.py` at commit `048aafe` (`TRAINING_AGENT_VERSION` 2), run
once, with no run dropped or re-run. `index.json` is the script's own index; the JSON files
are the script's output, unchanged.

| | Value |
|---|---|
| Model | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, bf16, vLLM, temperature 0 (set by the shared client) |
| Settings | `TUNECHECK_AGENT_*`, the same values as the #221 runs |
| Caps | `--max-steps 8 --max-tokens 30000 --max-attempts 2` |
| Job states | Made with `FakeTrainer`, no GPU training, the same inputs as #221: `fail` failed at step 4 of 6 with a planted `RuntimeError: CUDA error: an illegal memory access was encountered` (2 steps saved); `done` finished 6 of 6 |
| Command | `run_training_agent_repeats.py --work-dir live --out-dir runs --repeats 3 --max-attempts 2 --max-steps 8 --max-tokens 30000`, exit 0 |

## Run index

Every live run of the training agent so far. Canonical runs are the ones to cite.

| Run | Version | Exit / stop | Turns | Tool calls | Tokens in / out | Status | Why |
|---|---|---|---|---|---|---|---|
| `training-agent-note-fail-1.json` | 2 | submitted | 3 | read_job, read_attempt(1), submit_note; no errors | 2,006 / 180 | canonical | Current version |
| `training-agent-note-fail-2.json` | 2 | submitted | 3 | same | 2,006 / 180 | canonical | Current version |
| `training-agent-note-fail-3.json` | 2 | submitted | 3 | same | 2,006 / 180 | canonical | Current version |
| `training-agent-note-done-1.json` | 2 | submitted | 3 | same | 1,988 / 79 | canonical | Current version |
| `training-agent-note-done-2.json` | 2 | submitted | 3 | same | 1,988 / 79 | canonical | Current version |
| `training-agent-note-done-3.json` | 2 | submitted | 3 | same | 1,988 / 79 | canonical | Current version |
| `../training-agent-live-2026-12-05/training-agent-note-fail.json` (#221) | 1 | submitted | 3 | same | 2,006 / 148 | superseded | Made at version 1; #220 changed how `may_run_again` is worked out |
| `../training-agent-live-2026-12-05/training-agent-note-done.json` (#221) | 1 | submitted | 3 | same | 1,988 / 79 | superseded | Made at version 1 |
| `../training-agent-live-2026-12-05/training-agent-note-real-standin20.json` (#225) | 1 | submitted | 3 | same | 2,136 / 89 | superseded | Made at version 1, on a real 20-step QLoRA job; not repeated at version 2 |

No run failed, so none is marked failed. A failed run would stay in this table.

## What this shows and does not

- **6 of 6 runs submitted a note** at version 2, each in 3 turns with no tool errors. The
  notes' outcome fields (`status`, `failure_kind`, `may_run_again`) match the job states;
  code copies them, so this is expected.
- **The 3 repeats are not independent samples.** The shared client sends temperature 0, and
  within this server session the 3 repeats per state are identical in tool calls, token
  counts and note text. They show the run is reproducible, not how often the model succeeds.
  The effective sample is 1 note per job state at version 2.
- Across server sessions the output can still differ: the #221 `fail` run had the same 2,006
  input tokens but wrote 148 output tokens and different wording. The `done` notes match #221
  word for word.
- **Content problems remain.** The `fail` note says an illegal memory access "often points
  to an out-of-memory issue" and suggests a shorter sequence or smaller batch, which is the
  fix for out-of-memory, not for this error. `questions_for_human` holds advice and, for
  `done`, a statement, not questions. Read the note as a draft, not a diagnosis.
- The job states are fake. No real QLoRA job was explained.
