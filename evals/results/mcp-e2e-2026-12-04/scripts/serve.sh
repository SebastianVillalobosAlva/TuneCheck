#!/bin/bash
# Path C, VM step 4: the printed command, with the guide's two changes.
export VLLM_SERVER_DEV_MODE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
exec /home/exouser/.venvs/vllm/bin/vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 1536 --enforce-eager --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --enable-lora --max-lora-rank 8 --lora-modules candidate=/home/exouser/adapters/mcp-e2e/candidate --gpu-memory-utilization 0.88
