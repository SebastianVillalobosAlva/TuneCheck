#!/bin/bash
# vLLM for the k calibration runs: the final run's settings (PR #205), with the six control adapters.
export VLLM_SERVER_DEV_MODE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
A=/home/exouser/k-calib-2026-12-05/serve
exec /home/exouser/tunecheck-agents/venv/bin/vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 1536 --enforce-eager --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --enable-lora --max-lora-rank 8 --lora-modules u11=$A/u11 u12=$A/u12 u13=$A/u13 ben1=$A/ben1 ben2=$A/ben2 ben3=$A/ben3 --gpu-memory-utilization 0.88
