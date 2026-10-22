# Training GPU pilot

This is a development check for workflow 1, not the frozen evaluation suite or
the final preflight gate. It runs two synthetic cases against the base
`Qwen/Qwen3-8B`: one permitted address update and one refund that needs a human
decision. Both cases must read the ticket and customer record before acting.

Run the pilot on the GPU worker, with vLLM listening only on the worker's
loopback interface. The worker must have an NVIDIA driver (`nvidia-smi` must
work), the project installed, and vLLM serving the same model ID used below.
Qwen's vLLM setup uses `--enable-auto-tool-choice --tool-call-parser hermes`.
If testing thinking mode, use a vLLM release with the `qwen3` reasoning parser.
The adapter sends `enable_thinking` with each request and records the selected
setting in every episode.

```bash
vllm serve Qwen/Qwen3-8B \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --max-model-len 2048 --gpu-memory-utilization 0.9 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-reasoning --reasoning-parser qwen3

python -m tunecheck.training.pilot \
  --base-url http://127.0.0.1:8000/v1 \
  --model-id Qwen/Qwen3-8B \
  --thinking off \
  --runtime "vllm==<installed version>" \
  --precision bf16 \
  --output pilot-qwen3-8b.json
```

The pilot saves the full message and action trace, each case's deterministic
score, token usage when the server provides it, elapsed time, and GPU memory
snapshots. A passing score alone is insufficient: the report also checks the
read-before-action tool sequence and rejects unnecessary escalation or an
update during the refund case. Inspect failed episodes for prompt, parser, or
serving problems before drawing conclusions about the model. Record the
instance flavor, the exact vLLM and model revisions, and the instance's
measured SU usage alongside the report. Keep pilot artifacts and credentials
outside Git.

References: [Qwen vLLM deployment](https://qwen.readthedocs.io/en/stable/deployment/vllm.html),
[Jetstream2 GPU flavors](https://docs.jetstream-cloud.org/general/vmsizes/).
