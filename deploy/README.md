# Setting up TuneCheck

How to get TuneCheck running from a fresh clone. There are three ways in, from least to
most setup:

| Path | Needs | What you get |
|---|---|---|
| A. Fake run | A laptop | The whole state machine end to end on scripted stand-ins. Nothing is a result |
| B. Laptop trial | A laptop and Ollama | A small real model (Qwen3-1.7B) on a few cases, scored. Not a TuneCheck run, not a result |
| C. Real run | SSH access to the GPU VM, and uv on your laptop | Qwen3-8B base vs. a fine-tuned adapter on vLLM. The only path whose numbers count |

Any path can be driven from the command line, or from Claude Code or Codex through the MCP
server and the skill (section 4).

## 1. Get the code

You need git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and either
Linux (x86_64 or arm64, glibc 2.28 or newer) or an Apple silicon Mac on macOS 14 or newer.
The pinned PyTorch has no build for Intel Macs or for macOS 13, so `uv sync` fails there;
path C's laptop side has a way around that (section 5). uv installs Python 3.12 for you.

```bash
git clone https://github.com/gu-dsan6725/fall-2026-final-project-team-04.git tunecheck
cd tunecheck
uv sync --all-extras
uv run pytest -q          # should end in "passed"; a few tests that download models skip
```

On the GPU VM, if a vLLM server is running, it holds most of the GPU memory and the tests in
`tests/training/test_merge_adapter.py` fail with `CUDA error: out of memory`. Hide the GPU
from the tests with `CUDA_VISIBLE_DEVICES= uv run pytest -q`.

## 2. Path A: a fake run, no GPU

```bash
uv run python -m tunecheck.main --fake-run \
    --task "Audit our support adapter against Qwen3-8B on customer support."
```

It prints `run <id> ended in DONE: <reason>`. On the command line a fake approver stands in for the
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

`--model qwen3:0.6b` runs decision 0006's fallback if 1.7B is too slow; no other model is
accepted, so the run always records which model it was. It prints a short summary: the
model and its quantization, totals over the n cases it finished, how many episodes ended
in an error, and the folder (under `runs/laptop-trial/`) where each episode and its score
were saved as it finished. `--max-turns` caps the turns in an episode, `--max-tokens` the
tokens in one reply, and `--max-elapsed-s` the seconds in an episode. Ollama on another
port or machine: pass `--host`, or set `OLLAMA_HOST` as Ollama itself reads it (such as
`127.0.0.1:11500`; no scheme needed, and `http://` or `https://` without a port means 80
or 443, as in Ollama; a path such as `https://ollama.example/proxy` is kept for a
reverse proxy). The limits, the host and the output folder are checked before
Ollama is called, and the log says which address it used and where it came from.

Two kinds of failure look different:

- An episode that ended in an error (a reply cut off at `--max-tokens`, a request Ollama
  refused, the time limit) is scored as a task failure, but the summary counts these apart
  because they usually mean a setup problem. Read the episode file before blaming the model.
- If Ollama fails, or returns reasoning while thinking is off, the trial stops at that
  case (see `src/tunecheck/training/README.md`, "Ollama, for laptop trials only"). The
  summary still covers the cases finished before it, and says where it stopped.

## 4. Claude Code or Codex

The skill teaches your coding agent to run TuneCheck through six MCP tools, and to show
you the command to type whenever a run needs a person's decision. It never approves
anything itself, and it asks you before it starts a run. Full details are in
[skill/README.md](skill/README.md). In short:

```bash
uv run python -m tunecheck.platform.install_skill --client claude   # or --client codex
# then run the one command it prints, for example:
claude mcp add --scope user tunecheck -- uv run --project <repo> python -m tunecheck.platform.mcp_server \
    --db <repo>/runs/mcp-fake/tunecheck.db --fake-run
```

On Codex, also add `tool_timeout_sec = 3600` directly below the `[mcp_servers.tunecheck]`
line in `~/.codex/config.toml` (the installer prints this). Codex stops a tool call after
60 seconds otherwise, and a GPU run takes longer.

Restart your client, then ask it to "audit the support adapter with TuneCheck". It shows
what the run would audit and asks before starting. With the fake server it runs path A,
and stops at the suite approval with a command for you to type in your own terminal.

## 5. Path C: real runs on the GPU VM

Real runs happen on the Jetstream2 GPU VM (decision records 0004 and 0006). TuneCheck and
its agents run there; your laptop only runs the coding agent, which reaches the VM over SSH.

**On the VM, once:**

1. Clone the repo and run `uv sync --all-extras`, as in section 1. The repo is private,
   so a VM with no GitHub login cannot clone it (`could not read Username`). Without putting
   a token on the VM, send it a git bundle from your laptop:
   ```bash
   # on your laptop, in the clone
   git switch main && git pull
   git bundle create tunecheck.bundle HEAD main
   scp tunecheck.bundle exouser@<gpu-vm>:
   # on the VM
   git clone tunecheck.bundle tunecheck
   ```
   On today's GPU VM `~/tunecheck` already exists as an old copy that is not a git checkout,
   so clone into another folder (the 2026-12-01 runs used `~/tunecheck-main`) and use that
   path wherever this guide says `/home/exouser/tunecheck`.
   Use `tmux` on the VM for anything that has to outlive your SSH connection
   (`tmux new -A -s tunecheck`); a dropped connection otherwise stops it.
2. Install vLLM 0.32.0 in its own environment (not the project's; see the top of
   `src/tunecheck/training/README.md`) and run `vllm download-kernels` there once. On
   today's GPU VM it is already at `~/.venvs/vllm`.
3. Download the candidate adapter at its pinned commit, then copy only the files the
   adapter check allows into a serving folder. A private repo needs a Hugging Face login on
   the VM (`uv run hf auth login`, with a read token).
   ```bash
   uv run hf download <owner>/<repo> --revision <40 hex> --local-dir /home/exouser/adapters/download
   mkdir /home/exouser/adapters/candidate
   cd /home/exouser/adapters/download
   cp adapter_model.safetensors adapter_config.json /home/exouser/adapters/candidate/
   cp README.md smoke-result.json /home/exouser/adapters/candidate/ 2>/dev/null
   cd /home/exouser/tunecheck
   ```
   Do not serve the download folder itself. It also holds `.cache/`, `.gitattributes` and,
   for older exports, tokenizer files, and the check refuses it with
   `adapter directory contains unexpected files or directories`.
4. Print the `vllm serve` command for the base model and that adapter (Training's
   `serve_command`; this only builds the command, it starts nothing):
   ```bash
   uv run python -c 'import shlex; from pathlib import Path
   from tunecheck.training.audit_serving import serve_command
   print(shlex.join(serve_command("Qwen/Qwen3-8B", "<40 hex base revision>",
         {"candidate": Path("/home/exouser/adapters/candidate")})))'
   ```
   Run what it prints from the vLLM environment, inside `tmux`, with two changes:
   - Add `--gpu-memory-utilization 0.88`. Without it vLLM asks for 0.92 of the 20 GB GPU,
     more than is free, and exits during startup (`Free memory on device cuda:0 ... is less
     than desired GPU memory utilization`).
   - Set these in front of it:
     ```bash
     export VLLM_SERVER_DEV_MODE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
     ```
     Without `VLLM_SERVER_DEV_MODE=1` the server hides `/server_info`, the serving check
     cannot confirm what it serves, and every run ends `BLOCKED` at preflight. The other
     three keep vLLM's internal sockets on `127.0.0.1`; check with `ss -ltn` that only SSH
     and services you know about listen on another address.

   Training owns serving; "Serving for audit runs" in its README explains the checks.
5. Write a served run file, for example `run.json` in the repo. Its shape is in
   `src/tunecheck/platform/served_run.py` (`load_served_run`):
   ```json
   {"config": {"base_model": "Qwen/Qwen3-8B", "base_revision": "<40 hex>",
               "thinking_mode": false, "workflow": "customer_support_v2",
               "precision": "bf16",
               "eval": {"suite": "customer_support_v2@2920d22dbeae"},
               "candidate": {"source": "existing_adapter",
                             "adapter": "<owner>/<repo>@<40 hex>"}},
    "serving": {"base_url": "http://localhost:8000/v1", "runtime": "vllm-0.32.0",
                "candidate_model_id": "candidate",
                "adapter_path": "/home/exouser/adapters/candidate",
                "gpu_usd_per_hour": null, "flag_k": 2}}
   ```
   `eval.suite` names a frozen suite, so a run goes to the report without waiting for a
   suite approval. A frozen suite needs `flag_k`; 2 is the development value in
   `evals/DESIGN.md` and is never used for a reported result. Leave `eval` and `flag_k` out
   to draft from the workflow's draft suite, which a person then approves in every run.
   Set `gpu_usd_per_hour` to the instance's rate if you know it. Left null, spend is saved
   as unknown, never as zero.
6. Optional, for the auditor agent: add `"agents": {"instance": "<agents VM name>",
   "gpu_usd_per_hour": null}` to the file, and set the `TUNECHECK_AUDITOR_*` variables in
   `.env` (see `.env.example`). Without the block, the fake auditor writes the findings. A
   missing setting stops the run at the start, before any GPU work.
   To have the eval builder agent draft the suite too, add `"eval_builder_cases": 25` (the
   number of cases it aims for; one that stops early can send you fewer) to that block and set the `TUNECHECK_BUILDER_*` (or
   shared `TUNECHECK_AGENT_*`) variables. It runs only when the config names no frozen
   suite. Caps default to 60 turns and 600,000 tokens (`eval_builder_max_steps`,
   `eval_builder_max_tokens`). The draft is saved as `runs/<run_id>/eval_draft/suite.json`;
   read it before you approve, and do not edit it: the audit and the report both use that
   file, and a changed one fails the run.

**On your laptop, once:**

1. Make sure SSH logs in with a key and no prompt, and that a login shell on the VM finds
   `uv`. The registered command runs exactly this way (`BatchMode` makes it fail at once
   instead of waiting at a prompt nobody can answer):
   ```bash
   ssh -o BatchMode=yes exouser@<gpu-vm> "bash -lc 'uv --version'"
   ```
   It must print only uv's version line: anything else a login script prints would break
   the MCP connection, which shares that output. `Host key verification failed`: log in
   once with plain `ssh exouser@<gpu-vm>` and accept the key. `Permission denied
   (publickey,password)`: your key is not one SSH tries by itself, and the registered command
   names no key. Name it in `~/.ssh/config`, and use the alias as the address everywhere
   below (the alias also survives an IP change after the VM is unshelved):
   ```
   Host tunecheck-gpu
       HostName <current IP>
       User exouser
       IdentityFile ~/.ssh/<your key>
   ```
   If you would rather not edit `~/.ssh/config`, add `-i /full/path/to/your/key` after
   `ssh -T -o BatchMode=yes` in the command step 2 prints. The `open_terminal` line the
   server prints later carries no key, so add `-i` there too when you type it.
   `uv: command not found`: add `export PATH="$HOME/.local/bin:$PATH"` to
   `~/.bash_profile` on the VM if it has one, or else to `~/.profile` (a login shell reads
   only the first of these it finds). On today's GPU VM uv is in `~/.venvs/uv/bin`, so link
   it once: `mkdir -p ~/.local/bin && ln -s ~/.venvs/uv/bin/uv ~/.local/bin/uv`.
2. Install the skill and print the command that registers the server over SSH. The
   installer needs only Python's standard library, so it runs without the full install
   (and works on a Mac that cannot install PyTorch); run this from the clone:
   ```bash
   uv run --no-project --python 3.12 src/tunecheck/platform/install_skill.py --client claude \
       --vm exouser@<gpu-vm> --remote-repo /home/exouser/tunecheck --served-run run.json
   ```
   `--remote-repo` is the absolute path of the checkout on the VM (quote it if you use `~`,
   or your laptop's shell turns it into your laptop's home). Run the command it prints. If
   `tunecheck` is already registered, remove it first (`claude mcp remove tunecheck`, or
   `codex mcp remove tunecheck`): `mcp add` refuses a name that exists, and an older
   registration does not pass the SSH address the approvals need.

**Each run:** ask your coding agent to audit the adapter. When the run waits for you, it
shows a `--decide` command and, first, the line to open a terminal for it (`open_terminal`):
`ssh -t exouser@<gpu-vm> tmux new -A -s tunecheck`. Run that, then type the command there,
with your name. The command carries the run on (the audit itself, on the GPU), and a run
whose terminal closes cannot be resumed today; inside `tmux` it keeps going if your laptop
sleeps or the connection drops, and the same line reattaches. The server builds that line
from the SSH address you registered it with; `run_on_host`, the VM's own hostname, often
does not resolve from a laptop.

### Benchmark day, in order

The benchmarks deliverable needs numbers from this VM (`benchmarks/README.md`). With the
steps above done once, this is the whole session; run every step inside `tmux`.

1. **Time a cold model load.** Make sure nothing answers on port 8000 (the timer refuses
   to start otherwise, since an old server would be timed instead). Right after the VM
   boots, or after dropping the page cache
   (`sync && echo 3 | sudo tee /proc/sys/vm/drop_caches`), set step 4's variables and start
   vLLM through the timer, with the command step 4 printed (plus its memory flag) and the
   full path to the vLLM environment's `vllm`:
   ```bash
   uv run python -m benchmarks.model_loading --state cold \
       --base-url http://localhost:8000/v1 --label "Qwen3-8B bf16 + adapter" \
       --hardware "Jetstream2 g3.large" -- /path/to/vllm-env/bin/vllm serve <the rest>
   ```
   It prints the README row, appends the measurement to
   `benchmarks/results/model_loading.jsonl`, and leaves the server running for the batch.
2. **One run first.** `uv run python -m benchmarks.run_batch --served-run run.json --count 1
   --task "audit the support adapter" --runs-dir runs/bench-<date>-try --label "try"
   --max-batch-usd 2`. It should end at `REPORT_READY`. If it stops, the printed reason
   says where.
3. **The batch.** The same command with `--count 5` (or more), a new `--runs-dir`, the
   real label (model, precision, runtime, instance), a `--max-batch-usd` cap, and
   `--out benchmarks/results/<date>.json`. It runs one at a time, leaves each run at
   `REPORT_READY` undecided (do not decide them: the summary is already taken), and stops
   at the first run that does not make a report, or once known spend reaches the cap. A
   batch that stops prints its row marked STOPPED and saves no results file. Set
   `gpu_usd_per_hour` in `run.json`, or spend is unknown and the cap cannot bound it.
   `PREFLIGHT`'s pilot and `AUDIT_RUN` are both priced and counted against the cap (cost
   report version 7). A preflight that crashes mid-case saves unknown spend, and the
   runner lists that run under "unknown spend".
   **On a draft suite every run waits at `AWAITING_APPROVAL`** for a person, so the batch
   stops after run 1; name a frozen suite in `run.json` (step 5). To benchmark a draft
   suite, start each run with
   `uv run python -m tunecheck.main --db runs/bench-<date>/tunecheck.db --served-run
   run.json --task "..."`, approve it with the `--decide` command it prints, then `uv run
   python -m benchmarks.summarize --runs-dir runs/bench-<date> --label "..." --out
   benchmarks/results/<date>.json`. The time spent waiting for you is not counted as
   latency.
4. **Time a warm load.** Stop the server with the command step 1 printed
   (`kill -- -<pid>`, which reaches vLLM's worker processes too), wait until port 8000
   stops answering, then run step 1 again with `--state warm --stop`.
5. **Commit the numbers.** Copy the printed rows into the tables in `benchmarks/README.md`,
   and commit them with `benchmarks/results/<date>.json` and
   `benchmarks/results/model_loading.jsonl` in one pull request.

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

  Keep that terminal open. Then the model is at `http://127.0.0.1:8000/v1`.
- If TuneCheck runs on the Qwen VM, that VM has no key for the agents VM (do not copy one
  there). Relay through your laptop instead, with vLLM for the audit keeping port 8000:
  ```bash
  ssh -N -L 127.0.0.1:18001:127.0.0.1:8000 exouser@<agents-vm>
  ```
  ```bash
  ssh -N -R 127.0.0.1:18000:127.0.0.1:18001 exouser@<gpu-vm>
  ```
  In the Qwen VM's `.env`, set the agents' base URL to `http://127.0.0.1:18000/v1`. Both
  tunnels must stay up for the whole run, so keep the laptop awake.
- Settings: set the `TUNECHECK_AGENT_*` variables in `.env` once for all agents, or the
  `TUNECHECK_AUDITOR_*` ones to override them for the auditor (see `.env.example`).
- Use `--max-tokens 150000` for audits on it. The 5 audits of the unchanged fake in the
  auditor pilot used about 86k tokens each and submitted on step 20 of 20, so a 60k cap
  would have ended them in a fallback. On prompt v10, 5 audits of a regressed candidate
  used 106k to 119k tokens (laptop runs, not a server pilot), one only 192 under 120k. The cap is summed over all turns of one audit; the
  16k context limit applies to each single prompt.

## 6. When something goes wrong

| Symptom | Likely cause |
|---|---|
| `uv sync` fails on torch, on a Mac | An Intel Mac, or macOS 13 or older. Use Linux or an Apple silicon Mac on macOS 14+; for path C's laptop side, use the installer command in section 5 |
| The coding agent says the TuneCheck tools are missing | The server was registered in another folder; register again with `--scope user` |
| The MCP server fails to start over SSH | `ssh -o BatchMode=yes <vm> "bash -lc 'uv --version'"` fails, or prints more than uv's version (section 5) |
| An approval shows no `open_terminal` line | The server was registered without the SSH address: remove it and register again (section 5) |
| `cannot use run.json: the agents' model is not set up` | A `TUNECHECK_AUDITOR_*` variable is missing in the VM's `.env` (with #152) |
| `--decide must be typed by a person in a terminal` | The command was run by an agent or without a terminal; type it yourself |
| A run ends `BLOCKED` at preflight | Read the run's reason (`get_run`, or the run folder's `preflight-*.json`): the model failed the tool-use or memory check, or the server could not be verified |
| A run shows `running` and nothing moves | The terminal that carried it was closed; the run is not resumable today. Use `tmux` (section 5) |
| Every run ends `BLOCKED` at preflight, "server could not be verified" | vLLM was started without `VLLM_SERVER_DEV_MODE=1` |
| vLLM exits during startup, "Free memory on device cuda:0 ... is less than desired" | Add `--gpu-memory-utilization 0.88` (section 5, step 4) |
| A run ends `FAILED`, "adapter directory contains unexpected files or directories" | The served folder is a download or export folder; serve a folder with only the allowed files (section 5, step 3) |
| Tests fail on the VM with `CUDA error: out of memory` | vLLM holds the GPU; run `CUDA_VISIBLE_DEVICES= uv run pytest -q` |
| The laptop trial counts most episodes as errors | Read an episode file: usually `--max-tokens` or `--max-elapsed-s` is too low for the laptop |
| `laptop trial stopped: cannot reach Ollama` | Start Ollama (`ollama serve`) |

## What is not checked yet

- Path C ran on the GPU VM on 2026-12-01 at `af31b76`, with the smoke adapter and a
  frozen suite. A script played the coding agent: it started the server with the SSH
  command the installer printed (plus `-F` for a temporary SSH config), then
  `preview_run`, `start_run` (419 s, ending at `REPORT_READY`), `list_runs`, `get_run`,
  `get_report` and `list_pending_approvals`. Not checked there: installing vLLM from
  scratch (step 2), the agents' block (step 6), a draft suite's approval, and typing a
  `--decide` command in the terminal the `open_terminal` line opens. The agents' block
  has since run (next item).
- On 2026-12-04 a headless Claude Code session loaded the skill and called all six tools,
  on the fake server and on one real served run (`evals/results/mcp-e2e-2026-12-04/`),
  with the agents' block and the auditor on the agents VM. It added `-i` to the printed
  `mcp add` command and relayed the agents' tunnel through the laptop. A person then typed
  `--decide` in the `tmux` terminal on the VM and the run ended `DONE`. Still not checked:
  Codex, and a stranger following path C.
- `laptop_trial` has run only against a scripted Ollama server, never a live one. The
  connector it uses ran one case live on 2026-11-11, before this command existed (Training's
  README).
