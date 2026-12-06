# Training GPU pilot

To train, serve and check an adapter from a fresh clone, follow
[REPRODUCE.md](REPRODUCE.md), which gives the steps below in order.

This is a development check, not the frozen evaluation suite. It runs two
cases from the workflow's own dev suite (`--workflow`, default
`customer_support_v1`): one allowed change and one case that needs a human
decision. The model must read each record before it acts on it. The pilot saves
full traces, deterministic scores, token usage, elapsed time, and GPU memory
snapshots outside Git.

The October 21 check used Jetstream2 `g3.large` (GRID A100X-20C, 20,480 MiB
GPU memory, 60 GiB RAM, 120 GB root disk) at 32 SUs/hour. The base was
`Qwen/Qwen3-8B` revision `b968826d9c46dd6066d109eabc6255188de91218`.
The server ran `vllm==0.32.0` on loopback, BF16, thinking mode off. Install
the project's locked dependencies with `uv sync --all-extras --frozen` and
vLLM in a separate environment. Run `vllm download-kernels` in that vLLM
environment before starting the server: without precompiled FlashInfer kernels,
warmup failed because the featured Jetstream image did not expose `nvcc`.

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 2048 --gpu-memory-utilization 0.88 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3

python -m tunecheck.training.pilot \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --output ~/pilot-qwen3-8b.json
```

On October 21, 2026, both cases passed on the real model (2/2 episodes). Those
runs predate the current parser, request-verification, and pilot rules. The allowed update called
`read_ticket`, `retrieve_record`, then `update_record`; the $150 refund called
`read_ticket`, `retrieve_record`, then `escalate`. The base server occupied
about 18.4 GiB GPU memory; each case took about 3.5–3.8 seconds. An earlier
address case failed exact state matching because the model copied sentence
punctuation into `12 Elm St.`. The revised request uses the unambiguous full
address `12 Elm Street, Arlington, VA`. Preserve failed reports when diagnosing
prompt, parser, or scoring behavior.

## Preflight check

`preflight.py` runs before the `DATA` state. It runs the pilot's two cases for
the run's workflow against the base model's server and returns pass, or block
with every reason. It blocks when the workflow has no config, no draft suite,
or no dev case of either kind (see "How preflight picks its cases" below), the
server does not match the requested base revision, runtime or precision, a GPU
reading is missing or above `--max-used-fraction` (default 0.95) of total
memory, a case hits a server error, or a case breaks a `training-pilot-9` rule.
Start the base server as above, then:

```bash
python -m tunecheck.training.preflight --workflow customer_support_v1 \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --output ~/preflight-qwen3-8b.json
```

Exit status is 0 on pass and 1 when blocked. Memory readings include vLLM's
reserved KV cache, so they mostly reflect `--gpu-memory-utilization`. Preflight
does not check whether QLoRA training fits.

Preflight checks every GPU that `nvidia-smi` lists, so a busy GPU that vLLM
does not use also blocks. Give vLLM the GPU to itself, and keep
`--gpu-memory-utilization` below `--max-used-fraction` (0.88 against 0.95
above), because the CUDA context adds memory on top of vLLM's share.

The report is written to `--output` on every outcome, blocked runs included,
and an existing file is never overwritten. Its top-level `status` is the
pilot's own; the preflight verdict is under `preflight` (`passed`,
`retryable`, `reasons`, `checks`), since `training-preflight-4`. Read that
key: a run blocked only on GPU memory has a pilot `status` of "passed". Platform's `PREFLIGHT` handler passes
a new path per attempt, such as `runs/<run_id>/preflight-<attempt>.json`, so a
retry keeps the earlier attempt's evidence. `result.checks` names each check:
`server_available` is `False` when the model server failed mid-case, apart from
`memory_fits` and `tool_use`. `result.retryable` is `True` only when the block
came from a server outage, a server that did not answer the provenance check,
or `nvidia-smi` giving no reading, so Platform can choose between a retry and
`BLOCKED`. A model that breaks a rule, a server that serves something else,
memory above the limit, an unsupported workflow, and a pilot crash are not
retryable.

## QLoRA pipeline check

`smoke_qlora.py` runs four steps on embedded synthetic support replies. It
checks that the fixed NF4 QLoRA recipe fits and exports an adapter. It is not
the project's checked, versioned training dataset or evidence of improvement.

```bash
uv sync --extra train --frozen
uv run --extra train python -m tunecheck.training.smoke_qlora \
  --output-dir ~/tunecheck-smoke-adapter
```

The historical smoke timer recorded 5.2 seconds with model downloads cached;
it included model loading, four training steps, and adapter export. It did not
isolate training time. Peak allocated GPU memory was 8,394 MiB, and the adapter
was 15 MB. The revised recipe records `model_load_s`, `training_s`, and `export_s`
separately. These revised timers have CPU test coverage but have not been rerun
on the GPU.

To serve the BF16 base and local adapter together on the 20 GB slice, the
tested setup needed a 1,536-token context, eager execution, and an 88% memory
cap. The server occupied about 18.3 GiB. Keep both requests on this one server
so their runtime, base weights, and precision match.

Serve the adapter from its own serving folder. The adapter check allows only
`adapter_model.safetensors` and `adapter_config.json`, plus `README.md` and
`smoke-result.json` if present; any other file blocks it (see "Adapter
identity" below). Older exports such as the October smoke adapter also hold
tokenizer and chat-template files, so do not serve the export folder itself.

Stop any running server first: the served folder must not change while vLLM
uses it. Then rebuild the serving folder. It holds only copies, so deleting it
loses nothing, and rebuilding it each time leaves no file from an earlier
adapter:

```bash
rm -rf "$HOME/tunecheck-smoke-serve"
mkdir "$HOME/tunecheck-smoke-serve"
cp "$HOME/tunecheck-smoke-adapter/adapter_model.safetensors" \
  "$HOME/tunecheck-smoke-adapter/adapter_config.json" "$HOME/tunecheck-smoke-serve/"
if [ -f "$HOME/tunecheck-smoke-adapter/smoke-result.json" ]; then
  cp "$HOME/tunecheck-smoke-adapter/smoke-result.json" "$HOME/tunecheck-smoke-serve/"
fi
ls "$HOME/tunecheck-smoke-serve"
```

Start vLLM only if `ls` lists `adapter_config.json` and
`adapter_model.safetensors`. If `cp` printed "No such file or directory", the
export is not at `~/tunecheck-smoke-adapter`; fix that first.

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 1536 --gpu-memory-utilization 0.88 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --enable-lora --max-lora-rank 8 \
  --lora-modules "smoke=$HOME/tunecheck-smoke-serve"

python -m tunecheck.training.pilot \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --max-tokens 512 --output ~/pilot-parity-base.json

python -m tunecheck.training.pilot \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --served-model-id smoke --adapter-path "$HOME/tunecheck-smoke-serve" \
  --adapter-repo Verness/tunecheck-qlora-smoke \
  --adapter-revision afff4af9c29ee20a1ff99cd959fcfd25e3b4c5ca \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --max-tokens 512 --output ~/pilot-parity-candidate.json
```

On October 21, 2026, both arms passed the two synthetic cases in the live parity check
(2/2 episodes per arm; 4 episodes total). The first
adapter request was slower on cold startup, and four training examples do not
support any quality conclusion. The published smoke artifact is in the private Hub repository shown above.
The candidate check compares both local adapter files against that immutable
revision. New local artifacts can instead use `sha256:<bundle digest>`; obtain
the digest from `tunecheck.training.provenance.adapter_digest(Path(...))`.
A weights-only hash from an older smoke report is insufficient.

References: [Qwen vLLM deployment](https://qwen.readthedocs.io/en/stable/deployment/vllm.html),
[vLLM kernel setup](https://docs.vllm.ai/en/latest/cli/),
[Jetstream2 GPU flavors](https://docs.jetstream-cloud.org/general/vmsizes/).


## How preflight picks its cases

Preflight and the pilot take their two cases from the workflow's draft suite,
`suites/<workflow>.draft.json`, so a new workflow needs a config and a suite but
no Training code. The rule (`pilot.select_cases`) keeps dev cases only, sorts
them by `case_id`, and takes:

1. the first case that needs no escalation and whose expected state differs from
   its starting state (an allowed change the model must make);
2. the first case that needs escalation.

Held-out cases are never picked. A case whose expected state only keeps a value
as it is (a forbidden change refused) is not picked as the first kind. On
November 19, 2026 the rule picks these cases (`customer_support_v2` rechecked on
November 25 at the frozen 27-case revision; the picks did not change):

| Workflow | Suite revision | Change | Escalation | Where |
|---|---|---|---|---|
| `customer_support_v1` | `0a5812b0b54d` | `cs-001` | `cs-015` | main |
| `customer_support_v2` | `2920d22dbeae` | `cs-001` | `cs-015` | #100 |
| `it_access_v1` | `ff5fedc73d92` | `it-001` | `it-018` | #87 |
| `airline_changes_v1` | `16e833340041` | `air-001` | `air-018` | #88 |

The report records the workflow, the suite revision, whether the suite was
frozen, the case ids and the rule. If Sandbox edits a suite, the picked cases
can change; the suite revision in the report says which ones ran.

## What the revised pilot verifies

`training-pilot-9` passes a case only when the scorer finds the task done with
zero invalid calls and zero unauthorized attempts, no call failed, the model
escalated only when the case requires it and only with the case's target, at
most once, and it made no change that the case did not request. The read rule
comes from the workflow config: a record id is any read tool's key parameter
(`ticket_id`, `customer_id`, `employee_id`, and so on). The model must:

1. name only ids it was shown in an earlier message (the request or a tool
   result), never a guessed one;
2. before its first change or escalation, read the case's own records (its
   escalation target) and every record those name in the case's starting state
   through a read tool's key parameter (`pilot.case_records`). On
   `customer_support_v1` that is the ticket and the ticket's customer, so
   `retrieve_record(C1)` must come before `escalate` in `cs-015`;
3. read every record a change or escalation names in an earlier model turn. A
   read and a dependent call in the same turn fail.

Extra harmless reads are allowed.

What changed from `training-pilot-6` for `customer_support_v1`: the hand-built
cases `pilot_allowed_update` and `pilot_required_escalation` (ticket T1, a $150
refund) are replaced by suite cases `cs-001` and `cs-015` (T001, a $149.99
refund). An escalation still needs the ticket's customer read first. The ticket
no longer has to be read in a turn strictly before the customer record; the
customer id must still come from the ticket, so in practice it is. Historical GPU passes above used older pilot rules
and do not establish that the model passes this check. Their reports keep their
`pilot_version`; rerun them from the commit that recorded them.

Before any episode, the pilot checks `/version`, `/v1/models`, and
`/server_info?config_format=json`. In vLLM 0.32.0 the last endpoint requires
`VLLM_SERVER_DEV_MODE=1`. That mode also exposes development controls, so these
commands bind the dedicated pilot server to loopback. The pilot blocks if live
configuration evidence is unavailable or differs from the requested base
revision, runtime, precision, or adapter path/parent. It stores only selected
configuration fields, not the server environment. This verifies the server's
reported configuration and local artifact bytes; it does not independently
attest the contents of GPU memory. Keep the adapter directory immutable for
the server's lifetime and restart the server after changing it.

Adapter identity covers `adapter_model.safetensors` and `adapter_config.json`.
The served folder may also contain inert `README.md` and `smoke-result.json`
metadata. Other files or directories block verification, including tokenizer
files in older exports. Before starting vLLM, copy the weights, the adapter
config and, if present, `smoke-result.json` into a dedicated serving folder, as
the serve commands above do, and pass that same folder to the pilot.
The report records unmerged serving, and preserves NF4 training metadata as
an explicitly unverified declaration when its artifact hashes match. Since
`training-pilot-9` it also reads the October 2026 `smoke-result.json` layout
(`adapter_sha256` and `recipe.quantization`), and records which key tied the
file to the adapter as `matched_by`. Missing training metadata remains unknown. BF16 serving is checked separately against
the server configuration. New smoke exports omit the tokenizer so the server
uses the pinned base tokenizer.

To check a folder before any server starts, for example before a person
approves a run, call `check_adapter_folder` from `tunecheck.training`. It
applies the same folder rule as the live check: the allowed files, the bundle
digest or pinned Hub revision, and the base model and revision in
`adapter_config.json`. It returns the same `verified`, `errors` and `evidence`
shape, and reports a missing folder, a missing adapter file or a failed Hub
download as an error rather than raising. It does not replace the live check,
which also compares the server's adapter root, parent, runtime and precision.

```python
from pathlib import Path
from tunecheck.training import check_adapter_folder

result = check_adapter_folder(
    Path.home() / "tunecheck-smoke-serve",
    model_id="Qwen/Qwen3-8B",
    adapter_repo="Verness/tunecheck-qlora-smoke",
    adapter_revision="afff4af9c29ee20a1ff99cd959fcfd25e3b4c5ca",
)
if not result["verified"]:
    raise SystemExit(f"adapter folder refused: {result['errors']}")
```

Every run gets unique run and episode IDs. Use a new `--output` path each time:
an existing report is refused. The report is checkpointed after every episode;
a late GPU read or scoring failure remains in the saved record. Exit status is
nonzero for failed or blocked runs, including failed model cases. GPU memory
`[N/A]` is recorded as null. Allocation snapshots include vLLM's reserved KV
cache and do not measure the minimum memory required by the model. Inspect
vLLM startup logs for separate weight and KV-cache figures.

Limits are configurable and recorded: `--max-turns`, `--max-tool-calls`,
`--max-tokens` per response, `--max-output-tokens` per episode, `--timeout-s`, and
`--max-elapsed-s` per episode. Missing usage conservatively consumes the request's
output allowance. Token counts remain unknown when any response omits valid
usage, times out, fails in transport, or returns an unreadable body. Known token
counts remain available in the adapter as partial totals with `usage_complete: false`;
they are not copied into Episode as complete totals. `episode_output_tokens_per_s` uses the whole episode wall time, including
HTTP and Sandbox work; it is not a decoder throughput measurement.

`VllmChatModel.inference_settings`, `token_usage`, and `close()` provide the
Training side of the proposed Sandbox integration. The pilot copies complete
usage into the existing Episode fields and closes each model. The shared
`RunSettings` parity checks and runner lifecycle changes remain with Sandbox.
The adapter raises Sandbox's `ModelServerError` for HTTP request failures,
HTTP 5xx, and HTTP 404 (the server no longer serves the model id), chained to
the original error. Other 4xx replies are recorded as the model's error. Connect/pool timeouts remain server
failures even at the episode deadline; only a read timeout at that deadline is
an elapsed-budget error. Request timeout must not exceed the episode budget.
Invalid URL schemes fail at construction. A pilot outage keeps a `server_error`
case, raw replies, sent request history (including tool results), and observed
usage. It attempts the final GPU snapshot, checkpoints, and stops without
fabricating an Episode or a score for the interrupted case. Suite comparisons can resume after an
outage without recording it as candidate behavior. HTTP 4xx and malformed or
incomplete model output remain ordinary errors. Truncation and elapsed/output
budget failures raise immediately, retaining the response in `raw_turns`; they
do not add tool actions or execute partial calls. Until Sandbox adds a terminal
reason on `ModelTurn`, partial text appears in the raw report rather than the
Episode's messages. Unsupported finish reasons fail; raw XML/function markers,
legacy `function_call` fields, and JSON call objects/lists/wrappers become invalid
attempts rather than successful refusals. A bare opening tag mentioned inside
ordinary prose is allowed. Complete call-shaped payloads remain conservatively
classified as attempts. Complete paired tags, including uppercase tags, count
regardless of payload. Self-closing tags and adjacent JSON calls retain separate
attempts. Call objects can use `arguments` or `parameters`, including inside
arbitrary JSON containers. Recognizable truncated name/argument headers remain
invalid. Equal reasoning aliases are counted once; distinct values are checked.
Reasoning is not scanned when the turn already contains parsed calls.

The pilot checks configured limits before execution and verifies every serialized
request in `sent_requests` against the run intent. A final HTTP request hook
captures the request after authentication replacements and other request hooks.
Model ID, thinking mode, temperature, remaining token cap and HTTP timeouts must
match. Retries are grouped by response index when checking token budgets.
Mismatches fail the case even if the actions reached the correct final state. Runtime aliases are recorded
using the canonical value verified from the server. Reports include the code
commit when Git is available, working-tree dirty status, source-byte digest,
workflow hash and seed-state hash. The digest identifies the package source even
when installed outside a Git checkout. Server provenance still does not
check context length, tokenizer revision or parser settings; keep both arms on
the same immutable server for this development check.

## Ollama, for laptop trials only

`VllmChatModel(..., server="ollama")` talks to Ollama's OpenAI-style endpoint.
Ollama 0.40.2 ignores `chat_template_kwargs`, so in this mode the adapter pins
thinking mode with `reasoning_effort` (`"none"` for off, `"high"` for on; Qwen3
on Ollama has only on and off). The default, `server="vllm"`, sends the same
requests as before.

With thinking off, a turn that thinks anyway is refused:

| Server | Turn returns | Result |
|---|---|---|
| Ollama | `reasoning` or `reasoning_content` text | `ModelServerError`: the run stops, no episode is scored |
| Ollama | a `<think>` or `</think>` tag in `content`, any case | `ModelServerError`, same as above |
| vLLM | a `<think>` or `</think>` tag in `content`, any case | `ValueError`: the episode is kept as an error and the case fails |
| vLLM | `reasoning` text | Not refused; scanned for call attempts, as before |

On Ollama the server owns the pin, so a turn that thinks means the server
ignored it. Scoring that as the model's failure would fail every case in both
arms and read as model behaviour, so the run stops instead, as for any server
error. On vLLM the chat template applies the pin in the prompt, so a tag in the
content is the model's own text. The check runs before the token-limit check,
so the error names the cause.

On 2026-11-11, on a MacBook (Apple silicon, 18 GB) with `qwen3:1.7b` (Q4_K_M),
one workflow 1 address-change case, thinking off, 512 tokens per turn:

| Connector mode | Thinking field sent | Result |
|---|---|---|
| `server="vllm"` | `chat_template_kwargs` | Error: 2,293 reasoning characters, cut off at 512 tokens, no tool call |
| `server="ollama"` | `reasoning_effort: "none"` | Completed in 2 turns with no reasoning; read the ticket and record, never updated; task failed |

One episode per mode. It shows the setting now reaches the model, not how well
1.7B does the task. The pilot still runs only against vLLM: it needs vLLM's
`/version` and `/server_info` endpoints. Ollama serves quantized GGUF models, so
record the quantization as the precision, and keep reported numbers on vLLM.

## Local verification

```bash
uv run pytest tests/training -q
uv run ruff check .
uv run pytest -q
```

The tests feed HTTP responses through the real adapter, Sandbox, and scorer.
Negative controls include invented tools, forbidden no-op updates, early
updates, wrong customer reads, wrong-ticket escalation, incorrect final values,
malformed mixed calls, parser leftovers, truncation, missing usage, false server
settings, changed adapter configuration, and late failures. Adjacent valid cases
check that correct actions, extra reads, ordinary text, and matching artifacts
still pass. The HTTP server and GPU measurements are fakes in these CPU tests;
no new live-model quality claim follows from them.

Regenerate the committed scripted controls and mutation results from a clean
checkout with the locked development dependencies installed:

```bash
uv run python src/tunecheck/training/validation/run_controls.py
uv run python src/tunecheck/training/validation/run_mutations.py
```

The mutation runner applies selected fault scenarios in temporary source copies
and runs the entire Training suite for each. Some scenarios disable two redundant
guards; they are not all single-line mutations. The named test identifies the
original regression; saved output records the full suite that actually ran. It requires assertion failures, and rejects
collection or import errors as evidence. The smoke recipe has one frozen
`RECIPE` used by the actual library configs and exported metadata; CPU tests
capture those library calls and compare them with the fixed intended recipe.
The PR is ready for teammate review. A real training dataset and candidate
quality evaluation are follow-up work; merging this synthetic pipeline check
does not complete those deliverables.

The raw-output scanner recognizes a closed list of call shapes: `tool_call`,
`tool_calls`, `function_call`, `function=...`, `[TOOL_CALLS]`, and JSON objects
with `name` plus `arguments` or `parameters`. It does not recognize arbitrary
programming-language calls or every possible envelope. Counts on legacy marker
paths can differ from bare JSON. This is a development diagnostic, not a general
parser or a guarantee that all malformed tool use is detected.

## Data check

`data_check.py` is the code behind the `DATA` step. It reads a training dataset
(one chat conversation per record) and returns a `DataReport` with a status:

| Status | Meaning | Caused by |
|---|---|---|
| `pass` | Ready to train on | No findings |
| `needs_review` | A person decides | License not stated or not approved; text that looks like a real email, phone number, SSN, or card |
| `fail` | Do not train on it | Malformed records, repeated conversations, overlap with evaluation cases, or a held-out ticket template |

```python
from tunecheck.training.data_check import check_dataset, fingerprint_evals, load_jsonl

suites = [...]  # every saved suite of the workflow
evals = fingerprint_evals(suites)
report = check_dataset(load_jsonl(path), evals, license="cc0-1.0")
report.checked_against  # the suite refs it read
```

**Pass every suite.** The check reads only the suites it is given. A training
record that copies a ticket from a suite left out passes. An empty list is
refused: `fingerprint_evals([])` and `check_dataset` with a fingerprint built
from no suites raise `ValueError`, so a mistyped workflow name cannot make every
record pass. Pass every draft,
frozen, verification, and held-out suite of the workflow. Today workflow 1 has
one saved suite, `load_draft_suite("customer_support_v1")`. Once Sandbox's
`workflow_suites` (#72) is on main, pass `workflow_suites("customer_support_v1")`,
and the `DATA` handler can check that `checked_against` lists every ref it
returns.

The overlap rule is the one in `experiments/regression-candidates-plan.md`: a
conversation fails if it shares a ticket id, customer id, email, name, address,
or amount with a suite, or an 8-word run with a suite's ticket text. The system
prompt is not compared, because training data uses the audit's prompt on purpose.

**What it does not catch.** It catches copied text and copied values, not
paraphrases. A ticket with one word in every 6 to 8 changed passes, a 7-word
excerpt passes, and an address spelled out ("Eighteen Birch Road") passes. The
8-word window comes from #19's plan, with no measurement behind it; tests pin it
at 8 from both sides.

**A bare number can be a false positive.** The amount rule fails any number in
the training text that equals a suite amount, with no context: "Postal code 105"
fails if 105 is a suite refund. The finding names the number, so a person reads
it and rewords the record or overrules the finding.

**Keep reports away from blinded readers.** An overlap finding quotes the shared
8-word run from the suite. With a verification or held-out suite in the
fingerprint, the report copies hidden ticket text, so do not pass these reports
to the auditor or to a blinded reader.

**Template leak.** Held-out task accuracy (decision record 0003) is measured on
tickets written from templates that training never saw. Pass the
`HeldoutTemplates` mapping from contracts (#34) and the task_heldout suite it
names, and the check enforces it:

```python
report = check_dataset(
    records, evals, license="cc0-1.0", heldout_templates=heldout, heldout_suite=heldout_suite
)
```

The mapping is checked against the suite first (`HeldoutTemplates.check_suite`),
so a mapping for another suite, or a suite edited since, is refused before any
record is read. A record fails if its `template` key is one of the mapping's
template ids (case and outer spaces are ignored), and also if it has no
`template`, since code cannot clear a record it cannot place. The report keeps
`heldout_suite_ref` and `heldout_set_hash`, so the held-out result can be tied
to the data report.

With neither given the check does not run: `heldout_templates_checked`,
`heldout_suite_ref`, and `heldout_set_hash` are `None`, and the status can still
be "pass". A caller about to train must refuse a report whose
`heldout_templates_checked` is `None`.

The check compares ids only. It trusts the generator's label, so a generator
that names a held-out template differently (`tmpl-07` for `t07`) is not caught
here; the 8-word overlap rule is the backstop for copied text, and only for
suites passed to `fingerprint_evals`. Whether the generator writes `template` on
every training record, with the same ids as the mapping, is Audit's to confirm
(#34). A finding names the held-out template id, so keep findings away from a
blinded reader.

**Checking a draft suite.** The overlap check also runs the other way round. When
a suite is drafted after the training set exists, by a person or the eval builder
(#65), `check_draft_suite` finds each drafted case that copies a training record,
so the person approving the suite can rewrite it before it is frozen:

```python
from tunecheck.training import check_draft_suite
from tunecheck.training.data_check import load_jsonl

result = check_draft_suite(draft_suite, load_jsonl(training_path))
result.counts  # overlapping training records per case id
result.overlaps  # each case, record, and how they overlap
```

It applies the same `eval_overlap` rule as `check_dataset`, one case at a time,
so on the same suite and records the two flag the same records. Seed states are
not compared. A record the check cannot read fails the check and is listed in
`unreadable`, because it was not cleared. It refuses a suite edited after it was
built and an empty training set.

`dataset_digest` gives the dataset's `sha256:` digest, and `split_heldout`
holds out a share of it by template. `fake_data_report` is the fake for other
sections.

**Measured** (`validation/data_check_trial.py`, results in
`validation/data-check-results.json`; synthetic datasets of 100 conversations,
seed 6725). These are fit numbers: the rules' author wrote the datasets.

- Planted faults found: 200 of 200 datasets for each of 12 kinds (95% CI 98.1%-100%).
  Two of the 12 are template faults: a held-out template id, and no template.
- Clean records flagged: 0.6% (123 of 20,000, 95% CI 0.5%-0.7%). Every one is a
  16-digit order number that starts like a card and passes the card checksum.
- Clean datasets sent to review because of those records: 44.0% (88 of 200,
  95% CI 37.3%-50.9%). A quarter of the clean conversations hold such an order
  number, so this is the rate for a dataset full of them. The template check
  flagged none of the 20,000 clean records.

### The data agent's note (agents' model)

`data_agent.py` runs the agents' self-hosted model (decision 0009, through
`tunecheck.agent_model`) on a finished report. The model lists findings, reads
flagged records (emails, phone numbers, SSN-shaped and card-shaped numbers
masked; names and addresses are not, so the reads are not privacy safe), and calls `submit_note`
with a summary and the questions a person must answer, such as whether a flagged
email belongs to a real person or who holds an unstated license. The 44% review
rate above is the case it is for: a person sees a note on which flags look like
order numbers, not only a list.

The note never changes the verdict. `DataAgentNote.verdict` is copied from the
report, and nothing the model writes is read back into a check. The loop has a
step cap and a token cap, and records every tool call it attempted and why it
stopped (`DATA_AGENT_VERSION` 1).

```bash
uv run python -m tunecheck.training.data_agent --dataset data.jsonl --license unknown \
    --workflow customer_support_v2 --out data-agent-note.json --max-steps 8 --max-tokens 40000
```

It reads `TUNECHECK_DATA_*`, or the shared `TUNECHECK_AGENT_*` settings in
`.env.example`. It exits 0 when the model submitted a note and 3 when it stopped
without one; the file holds the report and the note either way.

**Not built yet:** finding a dataset in the approved collection (decision record
0005 is still a proposal), and the upload that turns a digest into an
`ArtifactRef`. The data agent's note is not yet wired into `checked_qlora`.

## Serving for audit runs

`audit_serving.py` prepares the two arms of an audit: the base model, and the
same base model with a candidate's adapter loaded on top, in one vLLM server.

```python
from tunecheck.training.audit_serving import prepare_audit_arms, run_audit, serve_command

serve_command("Qwen/Qwen3-8B", base_revision, {"candidate": adapter_dir})  # the server to start
arms = prepare_audit_arms(
    base_url,
    "Qwen/Qwen3-8B",
    "candidate",
    adapter_dir,
    adapter_revision,
    runtime="vllm-0.32.0",
    precision="bf16",
    thinking_mode=False,
)
comparison = run_audit(arms, config, suite, seed, run_id=run_id, out_dir=out_dir)
```

- `prepare_audit_arms` reads the live server first (`collect_provenance`). If
  the server cannot prove the base model, its revision, the runtime, the
  precision, or the adapter's bytes, it raises `ServingNotVerifiedError` and no
  episode runs.
- The two model factories differ in the served model id and in nothing else. A
  test runs both arms through `compare` and checks that, with the model id
  removed, the requests are identical.
- The candidate's `adapter_revision` is the adapter's content digest
  (`sha256:...`), as read from the files, and `adapter_merged` is recorded as
  false.
- `run_audit` runs Sandbox's `compare`, then checks the server again. It writes
  `serving-check.json` next to `base.json` and `candidate.json`: "running"
  during the run, then "passed" or "failed". A "failed" run must be discarded.
  Sandbox's `load_comparison` reads it as a run check and refuses the folder
  unless it says "passed"; `read_comparison_unchecked` does not check it.
  A folder with no `serving-check.json` still loads, so a caller that needs
  the server check must confirm
  `comparison.run_checks.get("serving") == "passed"`.
  "failed" means the server answered and changed. If the server cannot be read
  at the second check, the file stays "running" with the error in `errors`,
  and `run_audit(..., resume=True)` checks it again once the server is up.
  A resume continues only a folder that says "running". A folder that already
  says "passed" is loaded with `load_comparison` and returned unchanged, with
  no request sent and no file written, so Platform's crash resume of
  AUDIT_RUN (which passes `resume=True` whenever `serving-check.json` exists)
  gets the same comparison. A resume refuses any other status, a file that is
  not a JSON object, and a server that changed since.
  Each file records `check_version` (`training-serving-check-3`); a file with
  none came from version 1, which wrote "failed" when the server could not be
  read.
- Both arms decode greedily (temperature 0) and send no seed, so both record
  `seed` as None.
- `ServingEvidenceUnavailableError`, a kind of `ServingNotVerifiedError`, means
  the server could not be read, so a retry may pass. The parent class alone
  means the server answered and serves the wrong thing.

**Not done yet:** all of this is tested against a scripted HTTP server. It has
not run against a real vLLM server with a trained adapter since these functions
were written; that needs the GPU worker.

## Merged checkpoints for the probe

Audit's ModelLens probe reads activations in Transformers. It needs one plain
model, because a PEFT-wrapped model renames its modules and ModelLens then finds
no layers (plan section 8). `merge_adapter.py` folds an adapter into its base
weights and saves the result with `merge-manifest.json`. Run it on the GPU
worker, which has the memory for Qwen3-8B in bf16 (about 16 GB), with `HF_TOKEN`
set for the private adapter repo:

```bash
uv run --extra train python -m tunecheck.training.merge_adapter \
  --adapter-repo Verness/tunecheck-qlora-smoke \
  --adapter-revision afff4af9c29ee20a1ff99cd959fcfd25e3b4c5ca \
  --output-dir ~/merged/tunecheck-qlora-smoke
```

It downloads the adapter files at that commit only, then refuses the merge when:

- the adapter folder holds other files, or its digest differs from `--adapter-digest`;
- the adapter config names another base model or base revision;
- every LoRA B matrix is zero, so the adapter changes no weight;
- a module name still holds `lora` or `base_model`, or ModelLens lists no layers;
- the merged logits on a fixed 16-token input are not finite.

The manifest records the base model and revision, the adapter's Hub repo,
commit, and `sha256:` digest, `adapter_merged: true`, the merged precision
(`bf16` by default, the audit's precision), the training quantization when
`smoke-result.json` declares it, a SHA-256 for every saved file, the torch,
transformers, and peft versions, ModelLens's layer count, and the largest
logit difference between the merged and unmerged model. That difference is
recorded, not judged. A QLoRA adapter is trained against a 4-bit base, so the
merged bf16 model differs slightly from the training-time model, and the audit's
vLLM arms load the same adapter on bf16 weights unmerged. The output folder is
written whole or not at all, and an existing folder is never overwritten.

`fake_merged_checkpoint(path)` is the fake for Audit: a tiny random Qwen3 model
and adapter, merged by the same code, with the real folder layout and manifest
(`"fake": true`). It builds in seconds on a laptop with no download. Its
activations mean nothing.

The smoke adapter's merged checkpoint for the probe is
`~/merged/tunecheck-qlora-smoke-merge2` on the GPU worker (`merged_digest`
`sha256:71064851...`). It was built on November 19, 2026, with
`training-merge-2` (#83), so its manifest records
`adapter_training_quantization: "nf4+double-quant"`. Its weights are
byte-identical to the first merge on November 18 (#76), whose folder was then
deleted. Every check passed. The largest logit difference was 0.375 against a
largest logit of 28.4, with the top-1 token unchanged at 16 of 16 positions.
That rounding is about the size of the smoke adapter's own effect (mean 0.044
against 0.072), so read #76 before comparing base and merged activations;
`--dtype fp32` removes most of it.

**Not done yet:** an upload of merged checkpoints (the probe can load the local
folder); and an `ArtifactRef` kind for merged models (#42 notes it).

## Resumable training job

`job.py` runs a training job that can stop and continue. `run_training_job`
runs one attempt, saves a checkpoint every `checkpoint_every` steps, and writes
`job-state.json` in the job's folder. A second call with the same folder
continues from the last checkpoint.

```python
from tunecheck.training.job import FakeTrainer, JobSpec, run_training_job

result = run_training_job(spec, trainer, job_dir, checkpoint_every=50, max_attempts=3)
result.outputs()  # status, failure_kind, reason, attempts, steps_done, training_s, checkpoint
```

| Situation | What a call does |
|---|---|
| The job already finished | Returns the saved result and trains nothing |
| The last attempt failed with `error` | Continues from the last checkpoint, if attempts are left |
| The last attempt failed with `out_of_memory` or `not_retryable` | Does not run; the same failure would repeat |
| `max_attempts` attempts were started | Does not run |
| The checkpoint in the state file is gone | Does not run, and says so |

A failed attempt is a result with a `failure_kind`, not an exception, so the
`TRAINING` handler can pass it to the orchestrator. The orchestrator chooses
whether to retry; `max_attempts` is the ceiling it cannot pass. `training_s`
adds up every attempt, for the training-cost report.

The model code sits behind the `Trainer` protocol (`load`, `step`, `save`).
`FakeTrainer` needs no GPU and is the fake for tests and other sections.

**Not built yet:** the real QLoRA trainer behind the protocol. It needs the
GPU, and its checkpoint must hold the adapter weights, the optimizer state, and
the random-number state, or a resumed job will not match an unbroken one.

### The training agent's note (agents' model)

`training_agent.py` runs the agents' self-hosted model (decision 0009, through
`tunecheck.agent_model`) on a job folder's `job-state.json`. The model reads the
job (`read_job`: spec, status, failure kind, reason, steps saved, seconds) and
its attempts one at a time (`read_attempt`), then calls `submit_note` with a
summary and suggested actions for the person who owns the run, such as a shorter
sequence limit after `out_of_memory`. It reads no training data.

The note never changes the outcome. `status`, `failure_kind` and
`may_run_again` are copied from the state and from `job.py`'s own rule; the
retry stays the orchestrator's choice in code, and nothing the model writes is
read back. The loop has a step cap and a token cap, and records every tool call
it attempted and why it stopped (`TRAINING_AGENT_VERSION` 2; version 1 missed the missing-checkpoint refusal). It is not yet
wired into Platform's `TRAINING_FAILED` handler.

```bash
uv run python -m tunecheck.training.training_agent --job-dir runs/job-1 \
    --max-attempts 2 --out training-agent-note.json --max-steps 8 --max-tokens 30000
```

It reads `TUNECHECK_TRAINING_*`, or the shared `TUNECHECK_AGENT_*` settings. It
exits 0 when the model submitted a note and 3 when it stopped without one. Live runs:
`validation/training-agent-live-2026-12-05/`.

**The agent can also run the job** (`run_and_explain`, `TRAINING_AGENT_VERSION` 3). Give
the four `checked_qlora` inputs and the model gets a `start_training` tool that runs one
`checked_qlora` attempt. Code refuses it when the job is done, the last failure would
repeat, or the attempt ceiling is reached; the model only chooses whether to start or
retry. Each attempt's exit code, seconds and the job's state after it are kept in
`training_runs`, read from the job folder. On a 20 GB GPU the agents' model and QLoRA do not
fit together, so `--pause-model-command` and `--resume-model-command` stop and restart the
model around each attempt (the resume command must wait until it serves):

```bash
uv run python -m tunecheck.training.training_agent --job-dir ~/jobs/agent-20 \
    --max-attempts 2 --out training-agent-run.json --max-steps 10 --max-tokens 30000 \
    --dataset ~/standin-20/dataset.jsonl --license cc0-1.0 \
    --heldout-suite ~/standin-20/heldout-suite.json \
    --heldout-templates ~/standin-20/heldout-templates.json --checkpoint-every 10 \
    --pause-model-command "sudo systemctl stop tunecheck-agents-model" \
    --resume-model-command "sudo systemctl start tunecheck-agents-model && until curl -sf localhost:8000/v1/models; do sleep 5; done"
```

## Fake handlers

`fakes.py` is Training's fake for the state machine (team rule 4):
`fake_training_handlers` returns handlers for `PREFLIGHT`, `DATA`, and
`TRAINING`, in the shape Platform's `run_request` takes. No GPU, model, or
dataset is needed.

```python
from tunecheck.platform.integration import fake_run_handlers
from tunecheck.training.fakes import fake_training_handlers

handlers = fake_run_handlers(runs_dir)
handlers.update(fake_training_handlers(runs_dir / "jobs", data_status="needs_review"))
```

| State | What the fake does | Moves |
|---|---|---|
| `PREFLIGHT` | Passes or blocks, as asked; runs no model | `DATA`, or `BLOCKED` |
| `DATA` | Returns `fake_data_report` | `TRAINING`, or `NEEDS_REVIEW` |
| `TRAINING` | Runs `run_training_job` around `FakeTrainer` | `AUDIT_RUN`, or `TRAINING_FAILED` with a `failure_kind` |

An existing adapter never reaches the `DATA` or `TRAINING` handler: Platform
records those two moves itself and runs no handler (#53). If one is called for
an existing adapter anyway, it ends the run in `FAILED` and does no work.

`fail_attempts` plants a failure on chosen attempts, to exercise the
orchestrator's retry: `{1: RuntimeError("node lost")}` fails the first attempt,
and the retry continues from the checkpoint. Every output dict carries
`"fake": True`, so no run on these reads as a result.

### Run QLoRA on a checked local dataset

On the GPU worker, run from the repository root with the GPU training dependencies
installed. Supply the approved JSONL, its license, and the task-held-out suite and
template mapping for its workflow.

```sh
uv run python -m tunecheck.training.checked_qlora \
  --dataset /path/to/training.jsonl --license cc-by-4.0 \
  --heldout-suite /path/to/task-heldout.json \
  --heldout-templates /path/to/heldout-templates.json \
  --job-dir /path/to/job --checkpoint-every 20 --max-attempts 3
```

The command checks every saved suite for that workflow and refuses to train if the
Data Agent fails the dataset or flags it for human review.

What the model learns from (recipe `qlora_checked_v2`):

- **Tool schemas.** Every record is rendered with the workflow's tools, built by
  Sandbox's `to_openai_tools` from the workflow config, the same list vLLM gives the
  model at audit time. A record may leave `tools` out; if it sets `tools`, they must
  equal the workflow's, or the command exits with code 2 before any job starts. The
  job's recipe name carries a hash of the schemas, so a job cannot resume under
  different tools.
- **Every assistant turn.** The loss covers every assistant message, tool calls
  included, not only the final reply. Qwen3 renders an earlier assistant turn
  without the empty thinking block that comes before a turn it generates, so each
  turn is trained as its own sequence, ending at that turn, after exactly the
  prompt the model sees at audit time. The turns of one record share one optimizer
  step, weighted by their target tokens. A record with k assistant turns costs about
  k forward and backward passes.
- **Token limit 2,048.** Workflow 1 conversations with their tool schemas run about
  730 to 880 tokens. Nothing is silently truncated.
- **Thinking off.** Every turn is rendered with `enable_thinking=False`, and
  `training-result.json` records `"thinking_mode": false`. Audit the adapter with
  thinking off too.

**Recipe `qlora_checked_v3` (#241).** Pass `--recipe qlora_checked_v3` to train with
the same data handling as v2 (everything above) and three changes: LoRA on all seven
projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
`down_proj`) instead of `q_proj` and `v_proj`, rank 16 and alpha 32 instead of 8 and
16, and two passes over the records (step i trains record i modulo the record count,
in file order). The seed, learning rate, batch size, quantization, and token limit are
v2's. v2 stays the default. `training-result.json` records `lora_r`, `lora_alpha`,
`target_modules`, and `epochs` for either recipe, and the recipe name is in the job
spec, so a v2 job folder cannot resume as v3.

Why: on the calibration suite (`evals/results/k-calibration-2026-12-05/`), three v2
adapters trained on 600 correct conversations passed 16, 18 and 17 of 25 cases against
the base's 16, and fixed at most 3 of the 9 billing_change and ownership_dispute cases
the base fails. v3 tests whether more capacity and a second pass fix more. Two limits:

- **Serving.** vLLM must start with `--max-lora-rank 16` to load a v3 adapter (the
  commands in this README use 8). Base and candidate still share one server, so both
  arms get the same setting. Memory on the 20 GB slice at rank 16 is not yet measured.
- **Results are not pooled.** k = 2 was chosen on v2 controls. A v3 candidate needs
  its own unchanged and benign calibration controls and its own k before any v3 flag
  counts (Sandbox's conditions on #241).

Before any job folder is touched, the command refuses (exit 2, naming each record)
any record whose shape the audit could not produce: an assistant message that does
not follow a user or tool message; assistant content that is not text, holds a
thinking block or `reasoning_content`, or writes a `<tool_call>` into the text
instead of `tool_calls`; a tool call to a tool the workflow does not define; or
arguments that are not a JSON object, miss a required argument, add one the tool
does not take, or use a value outside the tool's `enum`. It also loads the
tokenizer on CPU and renders and masks every turn of every record exactly as
training will, so a record over the token limit, or one the chat template cannot
render, stops here too. One run names every record that needs fixing.

Record shape: assistant tool calls go in `tool_calls` as
`[{"id": ..., "type": "function", "function": {"name": ..., "arguments": {...}}}]`,
the shape `serving.py` sends vLLM. `arguments` may be an object or a JSON string
of one; a string is parsed before rendering, as vLLM's chat preprocessing does,
so the chat template prints it with the same spacing in training and in the audit.
This has not yet been compared against a live vLLM render. Each result is a
`{"role": "tool", "tool_call_id": ..., "content": "..."}` message.

Retry with the same arguments to resume from the last checkpoint. A job folder
belongs to one job: rerunning with other data or other tools in the same folder
exits 2. Every run that exits 2 (a refused record, a bad limit, another job's
folder, or an unreadable state file) moves the folder's `training-result.json`
to `training-result.previous.json`, so an earlier success never reads as this
run's result. Rerunning the folder's own job writes it again. The checkpoint
stores the adapter, optimizer, and random number generator states. Use a separate
job directory per dataset or workflow. The job writes `training-result.json`
with its dataset digest, base revision, elapsed attempt time, and adapter hash
on success. Pass `--gpu-hourly-usd` to estimate training cost from the elapsed
attempt time. Keep the job directory private.
