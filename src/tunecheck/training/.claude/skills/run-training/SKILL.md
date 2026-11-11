---
name: run-training
description: Run the TuneCheck Training section code step by step, using the commands that already exist in src/tunecheck/training, instead of writing new code. Covers the CPU checks on the laptop, the Qwen3-8B tool-use pilot on the GPU worker, the QLoRA smoke job, serving base plus adapter in vLLM with the base-versus-candidate parity check, and regenerating the validation evidence. Use this skill whenever someone asks to run, rerun, reproduce, smoke test, or check the training, fine-tuning, pilot, adapter, vLLM serving, or GPU part of TuneCheck, or asks "how do I run the training folder", even if they do not say "skill".
---

# Run the Training section

This skill runs code that is already in `src/tunecheck/training/`. It does not add
code. If a step fails because code is missing or wrong, stop, report the failure with
its output, and let the person decide whether to open a code task.

The long reference for every flag and rule is `src/tunecheck/training/README.md`.
Read it when a step below fails or when the person asks why a rule exists.

## Where each job runs

Training and serving need the GPU worker (Jetstream2 `g3.large`, 20 GB A100 slice).
The MacBook is for development only (section rule in
`src/tunecheck/training/AGENTS.md`).

| Job | Where | Who runs it |
|---|---|---|
| 1. CPU checks | Laptop | You (the agent) |
| 2. Base model pilot | GPU worker | The person |
| 3. QLoRA smoke job | GPU worker | The person |
| 4. Serve base plus adapter, parity pilot | GPU worker | The person |
| 5. Regenerate validation evidence | Laptop | You (the agent) |

GPU jobs are **(you)** items in the root `AGENTS.md`: they need the person's
accounts, SSH access, and Hugging Face token. For those jobs, print the exact
commands, explain what each one does, wait for the person to run them, and read
the output or report file they give back. Never invent a GPU result, a memory
figure, or a timing. If the person has not run it, the result is "not run".

Start by asking which job the person wants, unless the request already says. If
they say "run everything", do job 1 first; a failing CPU check means a GPU run would
waste paid hours.

## Job 1: CPU checks (laptop)

```bash
uv sync --all-extras
uv run pytest tests/training -q
uv run ruff check .
uv run pytest -q
```

Report the pass, fail, and skip counts for the Training tests and for the full
suite separately. Name every failing test. These tests use a fake HTTP server and
fake GPU readings, so a pass says nothing about live model quality.

## Job 2: Base model pilot (GPU worker)

Setup the person does once on the worker: install the project with
`uv sync --all-extras --frozen`, install `vllm==0.32.0` in a separate environment,
and run `vllm download-kernels` in that environment. Without the kernels, warmup
fails because the Jetstream image has no `nvcc`.

Terminal 1, the server (loopback only, because dev mode exposes control endpoints):

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 2048 --gpu-memory-utilization 0.88 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3
```

Terminal 2, the pilot. Use a new `--output` path every run, with the date in the
name; the pilot refuses to overwrite an existing report.

```bash
uv run python -m tunecheck.training.pilot \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --output ~/pilot-qwen3-8b-YYYYMMDD.json
```

Exit status is nonzero when any case fails or the run is blocked. A nonzero exit
is a result to report, not an error to work around.

## Job 3: QLoRA smoke job (GPU worker)

This trains four steps on four embedded synthetic replies. It checks that the fixed
NF4 QLoRA recipe fits on the GPU and exports an adapter. It is not evidence that
fine-tuning improves anything.

```bash
uv sync --extra train --frozen
uv run --extra train python -m tunecheck.training.smoke_qlora \
  --output-dir ~/tunecheck-smoke-adapter-YYYYMMDD
```

Read `smoke-result.json` in the output folder. Report `model_load_s`, `training_s`,
and `export_s` separately (do not add them into one "training time"),
`peak_gpu_memory_mib`, `adapter_merged`, and `adapter_revision`.

## Job 4: Serve base plus adapter, then the parity pilot (GPU worker)

Both arms must hit one server, so runtime, base weights, and precision match
(hard rule 5). Before starting the server, copy only `adapter_model.safetensors`
and `adapter_config.json` into a fresh serving folder. Any other file, such as
tokenizer files from an older export, blocks the pilot's adapter check. Do not
change that folder while the server runs.

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 1536 --gpu-memory-utilization 0.88 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --enable-lora --max-lora-rank 8 \
  --lora-modules smoke=$HOME/tunecheck-serve-adapter
```

Base arm:

```bash
uv run python -m tunecheck.training.pilot \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --max-tokens 512 --output ~/pilot-parity-base-YYYYMMDD.json
```

Candidate arm. For a local adapter that is not on the Hub, pass
`--adapter-revision sha256:<digest>`; get the digest from
`tunecheck.training.provenance.adapter_digest(Path(...))`. For the published smoke
adapter, use the repo and revision below.

```bash
uv run python -m tunecheck.training.pilot \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --served-model-id smoke --adapter-path "$HOME/tunecheck-serve-adapter" \
  --adapter-repo Verness/tunecheck-qlora-smoke \
  --adapter-revision afff4af9c29ee20a1ff99cd959fcfd25e3b4c5ca \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --max-tokens 512 --output ~/pilot-parity-candidate-YYYYMMDD.json
```

The 1,536-token context and `--enforce-eager` are what fit base plus adapter on the
20 GB slice. If the person changes them, record the new values next to the result.

## Job 5: Regenerate validation evidence (laptop)

Run from a clean checkout (`git status` shows nothing) so the recorded commit matches
the code.

```bash
uv run python src/tunecheck/training/validation/run_controls.py
uv run python src/tunecheck/training/validation/run_mutations.py
```

Then show `git diff --stat src/tunecheck/training/validation/`. A changed count in
`negative-controls.json` or `mutation-results.json` is a finding to report, not
noise to commit quietly.

## Reading a pilot report

The report is one JSON file. Read these fields and report them in a short table:

| Field | What to say |
|---|---|
| `status`, `pilot_pass` | Overall result: `passed`, `failed`, or blocked |
| `pilot_version` | Which pilot rules were in force (for example `training-pilot-6`) |
| `model_id`, `served_model_id`, `base_revision`, `adapter_revision` | What was tested |
| `runtime`, `precision`, `thinking_mode` | Must be identical across base and candidate arms |
| `code_commit`, `code_dirty` | Which code ran; a dirty tree weakens the record |
| `cases[].case_id`, `cases[].status`, `cases[].pilot_pass` | Per-case result |
| `cases[].observed_tools` vs `cases[].required_tools_in_order` | What the model did against what it had to do |
| `cases[].elapsed_s`, `input_tokens`, `output_tokens` | Cost per case; null means unknown, not zero |
| `cases[].error`, `errors` | Every failure, quoted |

Give every count its grain, for example "2 of 2 cases passed (one report, base arm,
Qwen3-8B, thinking off)". Two synthetic cases support a pipeline check, never a
quality claim. For a parity run, compare the base and candidate tables side by side
and flag any field in the runtime, precision, or thinking rows that differs.

Keep failed reports. The project rule is to report failed runs and invalid tool
calls, never to drop them. Reports stay outside Git; tell the person to note the
file path and the date.

## After a run

1. Add the result, with date, hardware, and the numbers, to
   `src/tunecheck/training/README.md` in the person's own pull request.
2. If the run finishes an item under "Progress" in
   `src/tunecheck/training/AGENTS.md`, tick it in the same pull request.
3. Do not commit model weights, adapters, or pilot reports. Git ignores
   `*.safetensors` and `models/`.

## When something fails

- Server will not start or warmup fails: check that `vllm download-kernels` ran in
  the vLLM environment, and that GPU memory is free (`nvidia-smi`).
- Pilot blocks before any case: the server's reported revision, runtime, precision,
  or adapter differs from the flags, or `VLLM_SERVER_DEV_MODE=1` is missing. Read
  the error; do not change the flags to match a wrong server.
- A case fails on the model's actions: that is a model result. Report it. If 8B
  struggles, the plan says to check the prompt, the tool-call parser, and the
  serving setup before considering 14B.
- Out of memory during the smoke job or serving: report the figure and the flags.
  Do not change the QLoRA recipe; the section uses one fixed recipe with no
  hyperparameter search.
