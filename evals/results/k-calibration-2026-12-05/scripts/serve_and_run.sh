#!/bin/bash
# Second half of after_training.sh, restarted after a GPU clash: wait for the training-agent live run
# (tunecheck-timing/live) to finish with Gemma, then stop Gemma, serve Qwen, run the six controls, restart Gemma.
export PATH=$HOME/.local/bin:$PATH
export HF_TOKEN_PATH=$HOME/.hf-sebastian/token
D=~/k-calib-2026-12-05
until grep -q FINISHED ~/tunecheck-timing/live/run-live.log 2>/dev/null; do sleep 30; done
echo "=== live run finished, taking the GPU $(date -u +%FT%TZ)"
sudo systemctl stop tunecheck-agents-model; sleep 15
rm -rf $D/serve/*/.cache
nohup $D/scripts/serve.sh > $D/vllm-2.log 2>&1 &
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/v1/models | grep -q Qwen3-8B && break; sleep 10; done
echo "=== qwen up $(date -u +%FT%TZ)"
$D/scripts/run_all.sh > $D/run_all.log 2>&1
pkill -f "vllm serve Qwen/Qwen3-8B"; sleep 20
sudo systemctl start tunecheck-agents-model
echo "=== pipeline done $(date -u +%FT%TZ)"
