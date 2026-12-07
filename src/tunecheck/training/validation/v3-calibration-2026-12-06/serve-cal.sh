#!/bin/bash
# vLLM for the v3 calibration: k-calib serve.sh settings (PR #205), six rank-16 controls.
# --max-loras stays at vLLM's default of 1, as in k-calib: run_cal.sh sends one control at a time.
export VLLM_SERVER_DEV_MODE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
A=/home/exouser/v3-2026-12-06/serve
exec /home/exouser/tunecheck-agents/venv/bin/vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 1536 --enforce-eager --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --enable-lora --max-lora-rank 16 --lora-modules u21v3=$A/u21v3 u22v3=$A/u22v3 u23v3=$A/u23v3 ben1v3=$A/ben1v3 ben2v3=$A/ben2v3 ben3v3=$A/ben3v3 --gpu-memory-utilization 0.88
