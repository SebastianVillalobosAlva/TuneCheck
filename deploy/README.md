# Setting up TuneCheck

How to get TuneCheck running from a fresh clone. There are three ways in, from least to
most setup:

| Path | Needs | What you get |
|---|---|---|
| A. Fake run | A laptop | The whole state machine end to end on scripted stand-ins. Nothing is a result |
| B. Laptop trial | A laptop and Ollama | A small real model (Qwen3-1.7B) on a few cases, scored. Not a TuneCheck run, not a result |
| C. Real run | SSH access to the GPU VM | Qwen3-8B base vs. a fine-tuned adapter on vLLM. The only path whose numbers count |

Any path can be driven from the command line, or from Claude Code or Codex through the MCP
server and the skill (section 4).

## 1. Get the code

You need git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Linux or
macOS 14 or newer (the pinned PyTorch has no macOS 13 build). uv installs Python 3.12 for
you.

```bash
git clone https://github.com/gu-dsan6725/fall-2026-final-project-team-04.git tunecheck
cd tunecheck
uv sync --all-extras
uv run pytest -q          # should end in "passed"; a few GPU-only tests skip
```

## 2. Path A: a fake run, no GPU

```bash
uv run python -m tunecheck.main --fake-run \
    --task "Audit our support adapter against Qwen3-8B on customer support."
```

It prints `run <id> ended in DONE`. On the command line a fake approver stands in for the
person at each approval, so the run goes straight to the end. Its files are in
`runs/<id>/` (`report.json`, `cost_and_latency.json`, the two arms' episodes). Then:

```bash
uv run python -m tunecheck.main --cost-report <id>
```

Through the MCP server (section 4), a fake run stops at each approval and waits for you to
type the decision, as a real run does.

## 3. Path B: a laptop trial with Qwen3-1.7B

This runs the base model alone, served by [Ollama](https://ollama.com/download), on the
first few cases of the customer support draft suite, and scores what it did. It checks the
sandbox and the scorer on a real model without a GPU. It is not a TuneCheck run (no state
machine, no candidate, no comparison), and Qwen3-1.7B at 4-bit is much weaker than the
reference model, so its numbers mean nothing about any fine-tune (decision record 0006).

```bash
ollama serve &                 # if the Ollama app is not already running
ollama pull qwen3:1.7b         # about 1.4 GB
uv run python -m tunecheck.platform.laptop_trial --cases 3
```

It prints a short summary: the model, its quantization and revision, and per-case counts
with n beside them. `--max-turns` and `--max-tokens` cap each episode. If Ollama returns
reasoning while thinking is off, the trial stops with an error rather than scoring it as
the model's failure (see `src/tunecheck/training/README.md`, "Ollama, for laptop trials
only").

## 4. Claude Code or Codex

The skill teaches your coding agent to run TuneCheck through five MCP tools, and to show
you the command to type whenever a run needs a person's decision. It never approves
anything itself. Full details are in [skill/README.md](skill/README.md). In short:

```bash
uv run python -m tunecheck.platform.install_skill --client claude   # or --client codex
# then run the one command it prints, for example:
claude mcp add --scope user tunecheck -- uv run --project <repo> python -m tunecheck.platform.mcp_server \
    --db <repo>/runs/tunecheck.db --fake-run
```

Restart your client, then ask it to "audit the support adapter with TuneCheck". With the
fake server it runs path A, and stops at the suite approval with a command for you to type
in your own terminal.

## 5. Path C: real runs on the GPU VM

Real runs happen on the Jetstream2 GPU VM (decision records 0004 and 0006). TuneCheck and
its agents run there; your laptop only runs the coding agent, which reaches the VM over SSH.

**On the VM, once:**

1. Clone the repo and run `uv sync --all-extras`, as in section 1.
2. Start vLLM 0.32.0 serving Qwen3-8B with the candidate adapter loaded as `candidate`.
   Training owns this step: see `src/tunecheck/training/README.md`, "Serving for audit
   runs" (`serve_command` prints the exact command).
3. Write a served run file, for example `run.json` in the repo. Its shape is in
   `src/tunecheck/platform/served_run.py` (`load_served_run`):
   ```json
   {"config": {"base_model": "Qwen/Qwen3-8B", "base_revision": "<40 hex>",
               "thinking_mode": false, "workflow": "customer_support_v1",
               "precision": "bf16",
               "candidate": {"source": "existing_adapter",
                             "adapter": "<owner>/<repo>@<40 hex>"}},
    "serving": {"base_url": "http://localhost:8000/v1", "runtime": "vllm-0.32.0",
                "candidate_model_id": "candidate",
                "adapter_path": "/home/exouser/adapters/candidate",
                "gpu_usd_per_hour": null}}
   ```
   Set `gpu_usd_per_hour` to the instance's rate if you know it. Left null, spend is saved
   as unknown, never as zero.
4. Optional, for the auditor agent (once PR #152 is merged): add `"agents": {"instance": "<agents VM name>",
   "gpu_usd_per_hour": null}` to the file, and set the `TUNECHECK_AUDITOR_*` variables in
   `.env` (see `.env.example`). Without the block, the fake auditor writes the findings. A
   missing setting stops the run at the start, before any GPU work.

**On your laptop, once:**

1. Make sure SSH logs in with a key and no prompt, and that `uv` is on the VM's path for a
   non-interactive shell. Both must work, because the coding agent cannot type a password
   or answer a host key question:
   ```bash
   ssh -o BatchMode=yes exouser@<gpu-vm> 'uv --version'
   ```
   If that prints `uv: command not found`, the VM adds uv to the path only for interactive
   shells. Move the line that adds `~/.local/bin` to the top of `~/.bashrc` on the VM,
   above the line that returns early for non-interactive shells.
2. Install the skill and print the command that registers the server over SSH:
   ```bash
   uv run python -m tunecheck.platform.install_skill --client claude \
       --vm exouser@<gpu-vm> --remote-repo /home/exouser/tunecheck --served-run run.json
   ```
   `--remote-repo` is the absolute path of the checkout on the VM. Run the command it
   prints.

**Each run:** ask your coding agent to audit the adapter. When the run waits for you, it
shows a `--decide` command. Open your own terminal on the VM (`ssh -t exouser@<gpu-vm>`)
and type it there, with your name. That command carries the run on (the audit itself, on
the GPU), so keep the terminal open until it returns. The result names the machine to
type it on as `run_on_host`, which is the VM's own hostname; use the SSH address you
registered with, not that name.

### The agents VM (Gemma)

Decision record 0009 puts the four non-orchestrator agents on a small self-hosted model on
a second instance, separate from the Qwen VM. This is the instance, as it is set up today:

- A Jetstream2 `g3.large` instance. Its IP changes every time it is unshelved, so use the
  current address from the Jetstream2 dashboard and never copy one into a file in the repo.
- The systemd service `tunecheck-agents-model` starts on boot. It runs vLLM 0.32.0 serving
  `google/gemma-4-E4B-it` at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, in bf16,
  with a 16k context and GPU memory use 0.85. The model is not gated and needs no Hugging
  Face token.
- It listens on `127.0.0.1:8000` only. Nothing is opened to the network, so reach it with
  an SSH tunnel from the machine that runs TuneCheck:

  ```bash
  ssh -N -L 8000:127.0.0.1:8000 exouser@<agents-vm>
  ```

  Keep that terminal open. Then the model is at `http://127.0.0.1:8000/v1`. If TuneCheck
  runs on the Qwen VM, open the tunnel from there.
- Settings today: the auditor reads the `TUNECHECK_AUDITOR_*` variables in `.env` (see
  `.env.example`). Once PR #150 lands, all four agents share one set of `TUNECHECK_AGENT_*`
  variables instead. That PR is still pending, so this guide changes then; until it merges,
  follow `.env.example` on your branch.
- Use `--max-tokens 150000` for audits on it. The 5 audits of the unchanged fake in the
  auditor pilot used about 86k tokens each and submitted on step 20 of 20, so a 60k cap
  would have ended them in a fallback. On prompt v10, 5 audits of a regressed candidate
  used 106k to 119k tokens (laptop runs, not a server pilot), one only 192 under 120k. The cap is summed over all turns of one audit; the
  16k context limit applies to each single prompt.

## 6. When something goes wrong

| Symptom | Likely cause |
|---|---|
| `uv sync` fails on torch, on a Mac | macOS 13 or older; use macOS 14+, or Linux |
| The coding agent says the TuneCheck tools are missing | The server was registered in another folder; register again with `--scope user` |
| The MCP server fails to start over SSH | `ssh -o BatchMode=yes <vm> 'uv --version'` fails (section 5) |
| `cannot use run.json: the agents' model is not set up` | A `TUNECHECK_AUDITOR_*` variable is missing in the VM's `.env` (with #152) |
| `--decide must be typed by a person in a terminal` | The command was run by an agent or without a terminal; type it yourself |
| A run ends `BLOCKED` at preflight | Read the run's reason (`get_run`, or the run folder's `preflight-*.json`): the model failed the tool-use or memory check, or the server could not be verified |
| A run shows `running` and nothing moves | The terminal that carried it was closed; the run is not resumable today |
| `laptop trial stopped: cannot reach Ollama` | Start Ollama (`ollama serve`) |

## What is not checked yet

- Path C has not run end to end on the GPU VM with these instructions; that waits for VM
  access. The SSH path is tested only with commands built in tests.
- No Claude Code or Codex session has loaded the skill yet. The MCP server was checked by
  hand over stdio on the fakes.
- Path B is tested against a scripted Ollama server; a live run is recorded in Training's
  README for one case on 2026-11-11.
