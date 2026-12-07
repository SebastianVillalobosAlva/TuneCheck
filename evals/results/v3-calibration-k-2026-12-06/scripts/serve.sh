#!/bin/bash
# vLLM for the v3 calibration controls and the prompt-gap test: the final run's settings (PR #205),
# rank 16 for the v3 adapters, the three zero adapters (rank 8) and ben1v3, ben2v3, ben3v3.
export VLLM_SERVER_DEV_MODE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
A=/home/exouser/v3-cal-2026-12-06/serve
exec /home/exouser/.venvs/vllm/bin/vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 1536 --enforce-eager --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --enable-lora --max-lora-rank 16 --lora-modules u11=$A/u11 u12=$A/u12 u13=$A/u13 ben2v3=$A/ben2v3 ben3v3=$A/ben3v3 ben1v3=/home/exouser/adapter-v3-ben1 --gpu-memory-utilization 0.88
