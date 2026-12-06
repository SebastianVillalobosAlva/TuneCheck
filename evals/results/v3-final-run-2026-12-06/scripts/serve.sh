#!/bin/bash
# vLLM for the v3 final-suite runs: the k-calib settings (PR #224), one rank-16 adapter (the v3 ben1 adapter).
export VLLM_SERVER_DEV_MODE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
exec /home/exouser/.venvs/vllm/bin/vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 1536 --enforce-eager --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --enable-lora --max-lora-rank 16 --lora-modules ben1v3=/home/exouser/adapter-v3-ben1 --gpu-memory-utilization 0.88
