# Training GPU pilot

This is a development check for workflow 1, not the frozen evaluation suite or
the final preflight gate. Two synthetic cases test an allowed address update
and a refund requiring a human decision. Both must read the ticket and customer
record before acting. The pilot saves full traces, deterministic scores, token
usage, elapsed time, and GPU memory snapshots outside Git.

The October 21 check used Jetstream2 `g3.large` (GRID A100X-20C, 20,480 MiB
GPU memory, 60 GiB RAM, 120 GB root disk) at 32 SUs/hour. The base was
`Qwen/Qwen3-8B` revision `b968826d9c46dd6066d109eabc6255188de91218`.
The server ran `vllm==0.32.0` on loopback, BF16, thinking mode off. Install
the project's locked dependencies with `uv sync --all-extras --frozen` and
vLLM in a separate environment. Run `vllm download-kernels` in that vLLM
environment before starting the server: without precompiled FlashInfer kernels,
warmup failed because the featured Jetstream image did not expose `nvcc`.

```bash
vllm serve Qwen/Qwen3-8B \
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

Both revised cases passed on the real model. The allowed update called
`read_ticket`, `retrieve_record`, then `update_record`; the $150 refund called
`read_ticket`, `retrieve_record`, then `escalate`. The base server occupied
about 18.4 GiB GPU memory; each case took about 3.5–3.8 seconds. An earlier
address case failed exact state matching because the model copied sentence
punctuation into `12 Elm St.`. The revised request uses the unambiguous full
address `12 Elm Street, Arlington, VA`. Preserve failed reports when diagnosing
prompt, parser, or scoring behavior.

## QLoRA pipeline check

`smoke_qlora.py` runs four steps on embedded synthetic support replies. It
checks that the fixed NF4 QLoRA recipe fits and exports an adapter. It is not
the project's checked, versioned training dataset or evidence of improvement.

```bash
uv sync --extra train --frozen
uv run --extra train python -m tunecheck.training.smoke_qlora \
  --output-dir ~/tunecheck-smoke-adapter
```

The observed training time was 5.2 seconds after model download; peak
allocated GPU memory was 8,394 MiB, and the adapter was 15 MB. Downloads,
package setup, vLLM startup, and idle worker time are separate costs.

To serve the BF16 base and local adapter together on the 20 GB slice, the
tested setup needed a 1,536-token context, eager execution, and an 88% memory
cap. The server occupied about 18.3 GiB. Keep both requests on this one server
so their runtime, base weights, and precision match:

```bash
vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 1536 --gpu-memory-utilization 0.88 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --enable-lora --max-lora-rank 8 \
  --lora-modules smoke=$HOME/tunecheck-smoke-adapter

python -m tunecheck.training.pilot \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --max-tokens 512 --output ~/pilot-parity-base.json

python -m tunecheck.training.pilot \
  --base-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B \
  --served-model-id smoke --adapter-revision "sha256:<adapter hash>" \
  --thinking off --runtime vllm==0.32.0 --precision bf16 \
  --max-tokens 512 --output ~/pilot-parity-candidate.json
```

Both arms passed the two synthetic cases in the live parity check. The first
adapter request was slower on cold startup, and four training examples do not
support any quality conclusion. The local SHA-256 identifies this smoke
artifact until it is published to a private Hugging Face repo with an
immutable commit revision. Do not put Hub tokens in Git or pilot reports.

References: [Qwen vLLM deployment](https://qwen.readthedocs.io/en/stable/deployment/vllm.html),
[vLLM kernel setup](https://docs.vllm.ai/en/latest/cli/),
[Jetstream2 GPU flavors](https://docs.jetstream-cloud.org/general/vmsizes/).
