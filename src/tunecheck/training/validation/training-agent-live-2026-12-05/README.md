# Training agent, first live runs (2026-12-05)

Two runs of `tunecheck.training.training_agent` against the agents' model on
`tunecheck-agents`, at commit `d26d835` (PR #219, `TRAINING_AGENT_VERSION` 1). Both files
are kept as written.

| | Value |
|---|---|
| Model | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, bf16, vLLM |
| Caps | `--max-steps 8 --max-tokens 30000`, `--max-attempts 2` |
| Job states | Made with `FakeTrainer`, no GPU training: `live-fail` failed at step 4 of 6 with a planted `RuntimeError: CUDA error: an illegal memory access was encountered` (2 steps saved); `live-done` finished 6 of 6 |

| Run | Exit | Model turns | Tool calls | Tokens in / out | Stop | Outcome fields (from code) |
|---|---|---|---|---|---|---|
| `training-agent-note-fail.json` | 0 | 3 | read_job, read_attempt(1), submit_note; no errors | 2,006 / 148 | submitted | failed, error, may run again |
| `training-agent-note-done.json` | 0 | 3 | read_job, read_attempt(1), submit_note; no errors | 1,988 / 79 | submitted | done, no failure, no further attempt |

## What this shows and does not

- The training agent calls a model: Gemma read the job through its tools and submitted a
  note in both runs (n=2). Two runs say nothing about how often it does so.
- The notes' outcome fields match the job states, as they must: they are copied by code.
- **Content problems in the notes.** The failed run's note calls an illegal memory access a
  possible memory issue and suggests a shorter sequence or smaller batch, which is the fix
  for out-of-memory, not for this error. In both notes `questions_for_human` holds advice,
  not questions. A person should read the note as a draft, not as a diagnosis.
- These ran under version 1. PR #220 changes how `may_run_again` is worked out (version 2);
  run where the job folder is, it gives the same values for these two states (it also
  checks that the saved checkpoint folder exists).
- The job states are fake. No real QLoRA job was explained.

**Superseded** by the version 2 runs in `../training-agent-live-v2-2026-12-05/` (#223),
whose README holds the index of every training agent run. These two files stay as written.
