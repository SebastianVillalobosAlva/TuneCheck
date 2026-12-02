# Reproducing Training: train, serve, check

This is the order to follow, from a fresh clone, to train an adapter, serve it
next to the base model, and check both arms. Each step links to the README
section that explains it; this page holds only the commands, in order, and what
to check after each one.

**Status.** Every command below exists on `main` and is covered by CPU tests.
Nobody outside Training has followed this page end to end on the GPU yet, so the
"a stranger can run training and serving from the docs" item stays unticked
until someone does and reports what broke. If a step fails, write down the
command, the error, and the step number, and open an issue for Training.

## What you need

| Need | Detail |
|---|---|
| A GPU with about 20 GB | The tested machine is a Jetstream2 `g3.large` (A100X-20C slice, 20,480 MiB). Qwen3-8B in bf16 with one adapter used about 18.3 GiB |
| Python tooling | `uv` and Python 3.12 |
| A second Python environment for vLLM | vLLM 0.32.0 goes in its own environment, not the project's |
| Read access to the repo | `gu-dsan6725/fall-2026-final-project-team-04` is private; ask a team member to add you, or use a copy of the code you were given |
| A Hugging Face token (`HF_TOKEN`) | Only to download a private adapter or push one. Training your own adapter locally needs none beyond the public base model |
| `tmux` | So a long job survives a dropped SSH connection |

Fixed versions used everywhere below: base `Qwen/Qwen3-8B` at revision
`b968826d9c46dd6066d109eabc6255188de91218`, runtime `vllm==0.32.0`,
precision `bf16`, thinking mode off.

## Step 0. Check the code without a GPU (any machine)

```bash
git clone https://github.com/gu-dsan6725/fall-2026-final-project-team-04.git ~/tunecheck
cd ~/tunecheck
uv sync --all-extras --frozen
uv run pytest tests/training -q
```

Expect every test to pass. These tests use a scripted model server and a fake
trainer, so they prove the checks work, not that a model is good. See "Local
verification" in [README.md](README.md).

## Step 1. Set up the GPU machine (once)

```bash
tmux new -A -s tunecheck
cd ~/tunecheck && uv sync --all-extras --frozen
uv venv ~/vllm-env --python 3.12
uv pip install --python ~/vllm-env/bin/python vllm==0.32.0
~/vllm-env/bin/vllm download-kernels
```

`vllm download-kernels` matters: on the featured Jetstream image, warmup failed
without it because `nvcc` was missing (README, top section).

## Step 2. Train an adapter

The pipeline check trains four steps on embedded synthetic replies. It proves
the fixed QLoRA recipe fits and exports an adapter; it is not a candidate and
says nothing about quality.

```bash
uv run --extra train python -m tunecheck.training.smoke_qlora \
  --output-dir ~/tunecheck-smoke-adapter
```

Check: `~/tunecheck-smoke-adapter` holds `adapter_model.safetensors`,
`adapter_config.json`, and `smoke-result.json`, which records `model_load_s`,
`training_s`, and `export_s` apart. The output folder must not exist yet; the
script refuses to overwrite one.

Do not run `uv sync --extra train` on its own: it removes the dev extra
(pytest, ruff) that step 0 needs. Step 1's `--all-extras` already installed the
training dependencies.

For a real candidate, train on a checked dataset instead (tool schemas, loss on
every assistant turn, 2,048 tokens, recipe `qlora_checked_v2`):

```bash
uv run --extra train python -m tunecheck.training.checked_qlora \
  --dataset /path/to/training.jsonl --license cc-by-4.0 \
  --heldout-suite /path/to/task-heldout.json \
  --heldout-templates /path/to/heldout-templates.json \
  --job-dir ~/jobs/<job-name> --checkpoint-every 20 --max-attempts 3 \
  --gpu-hourly-usd <rate, or leave the flag out>
```

It refuses to train if the dataset check fails. If it stops, run the same
command again: it resumes from the last checkpoint. `training-result.json` in
the job folder records `training_s` and `estimated_training_cost_usd` for that
job alone, apart from any comparison report. See "Run QLoRA on a checked local
dataset" in [README.md](README.md). Its adapter takes the place of
`~/tunecheck-smoke-adapter` in step 4.

## Step 3. Serve the base model and run preflight

Start the server in its own `tmux` window, from the vLLM environment:

```bash
VLLM_SERVER_DEV_MODE=1 ~/vllm-env/bin/vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 2048 --gpu-memory-utilization 0.88 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3
```

`VLLM_SERVER_DEV_MODE=1` exposes `/server_info`. Without it the checks cannot
confirm the precision, and preflight blocks. Then, from the project:

```bash
uv run python -m tunecheck.training.preflight --workflow customer_support_v2 \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --output ~/preflight-qwen3-8b.json
```

Check: the exit status is the verdict, 0 for pass and 1 for blocked. The last
log line is a JSON summary with every reason. The `--output` file is the
pilot's report: it holds the two cases and their errors, but not the GPU memory
check, so a run blocked only on memory still says `"status": "passed"` in that
file (a known gap, found in review). Read the exit status and the last log
line, not the file alone. Keep `--gpu-memory-utilization` (0.88) under preflight's
`--max-used-fraction` (0.95). See "Preflight check" in [README.md](README.md).

Every attempt needs a new `--output` path. Preflight and the pilot never
overwrite a report, so running a step again with the same path stops with
`FileExistsError` before any check runs. Number them instead, such as
`~/preflight-qwen3-8b-2.json`.

## Step 4. Serve base and adapter together

Stop the base-only server first. Serve the adapter from a folder that holds only
the adapter files: the adapter check refuses tokenizer or template files
(issue #121), so never serve an export folder directly.

```bash
rm -rf "$HOME/tunecheck-smoke-serve" && mkdir "$HOME/tunecheck-smoke-serve"
cp "$HOME/tunecheck-smoke-adapter/adapter_model.safetensors" \
  "$HOME/tunecheck-smoke-adapter/adapter_config.json" \
  "$HOME/tunecheck-smoke-adapter/smoke-result.json" "$HOME/tunecheck-smoke-serve/"
DIGEST="sha256:$(uv run python -c 'from pathlib import Path
from tunecheck.training.provenance import adapter_digest
print(adapter_digest(Path.home() / "tunecheck-smoke-serve"))')"
uv run python -c 'import sys; from pathlib import Path; from tunecheck.training import check_adapter_folder
print(check_adapter_folder(Path.home() / "tunecheck-smoke-serve", model_id="Qwen/Qwen3-8B",
      adapter_revision=sys.argv[1])["errors"])' "$DIGEST"
```

A locally trained adapter has no Hub commit, so its revision is `DIGEST`, the
content digest of its weights and config. The last command checks the folder
with no server, by the same rule the live check uses, and prints its errors.
Start vLLM only when it prints `[]`:

```bash
VLLM_SERVER_DEV_MODE=1 ~/vllm-env/bin/vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 1536 --gpu-memory-utilization 0.88 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --enable-lora --max-lora-rank 8 \
  --lora-modules "smoke=$HOME/tunecheck-smoke-serve"
```

The 1,536-token context and `--enforce-eager` are what fit base plus adapter on
the 20 GB slice. See "Serving for audit runs" in [README.md](README.md).

## Step 5. Check both arms on one server

Use the `DIGEST` from step 4 (run that line again in a new shell):

```bash
uv run python -m tunecheck.training.pilot --workflow customer_support_v2 \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --max-tokens 512 --output ~/pilot-parity-base.json

uv run python -m tunecheck.training.pilot --workflow customer_support_v2 \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --served-model-id smoke --adapter-path "$HOME/tunecheck-smoke-serve" \
  --adapter-revision "$DIGEST" \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --max-tokens 512 --output ~/pilot-parity-candidate.json
```

Check: each command exits 0, and each report says `"status": "passed"` and
`"pilot_pass": true`. A pilot that could not reach the server exits 1 and says
`"status": "blocked"`, so check the values, not only that the keys exist. Both
reports must also record the same runtime, precision, and thinking mode. A Hub adapter uses `--adapter-repo
<owner>/<repo> --adapter-revision <40-hex commit>` instead of the digest. As
in step 3, use a new `--output` path for every attempt.

## Step 6. A full audit run

A full base-versus-candidate audit runs through Platform's state machine, which
calls Training's `prepare_audit_arms` and `run_audit`. Its run config names the
adapter as `<owner>/<repo>@<40-hex commit>` and refuses a `sha256:` digest, so
first push the serving folder to a private Hugging Face repo (needs `HF_TOKEN`
with write access) and note the commit it prints:

```bash
uv run python -c 'import sys; from pathlib import Path; from huggingface_hub import HfApi
api = HfApi(); api.create_repo(sys.argv[1], private=True, exist_ok=True)
print(api.upload_folder(repo_id=sys.argv[1], folder_path=Path.home() / "tunecheck-smoke-serve").oid)' \
  <your-hf-user>/tunecheck-smoke
```

`exist_ok=True` reuses a repo that already exists without changing its
visibility, so if you reuse a name, check on the Hub that the repo is private.

Then follow "Path C: real runs on the GPU VM" in
[deploy/README.md](../../../deploy/README.md), with
`"adapter": "<your-hf-user>/tunecheck-smoke@<commit>"` in the run file. Its
step 3 downloads that commit into a new folder. `hf download --local-dir` also
writes a `.cache` folder there, which the adapter check refuses, so copy the
downloaded adapter files into a fresh serving folder as in step 4, check it
with `check_adapter_folder(..., adapter_revision="<commit>",
adapter_repo="<your-hf-user>/tunecheck-smoke")`, and use that folder as the
run file's `adapter_path` and in `--lora-modules`.

## What to keep, and what never to commit

- Keep every report file, failed and blocked ones included. Each records the
  code commit, base revision, adapter revision, runtime, precision, and
  thinking mode; a result without them is not reportable.
- Never commit adapter weights (`*.safetensors`), merged models, or tokens.
  Push adapters to a private Hub repo and refer to them by commit.
- Numbers for the paper come from Qwen3-8B on the GPU only, never from the
  laptop path.

## Known gaps

- The revised pilot and preflight rules (`training-pilot-9`) have CPU tests but
  have not been rerun on the GPU since October 21, 2026.
- The time and cost of one real training job are not measured yet. PR #185
  holds the runbook for that measurement.
- The thinking-mode setting is off in every command here, but the team has not
  pinned it formally (Training's AGENTS.md, week 1).
