#!/bin/bash
# Wait for the three trainings, push, serve, run the six controls, then give the GPU back to Gemma.
export PATH=$HOME/.local/bin:$PATH
export HF_TOKEN_PATH=$HOME/.hf-sebastian/token
D=~/k-calib-2026-12-05
while ! grep -q "all done" $D/train-all.log; do sleep 30; done
cd ~/tunecheck-k
uv run --no-sync python $D/scripts/push_and_configs.py > $D/push.log 2>&1 || { echo "push failed"; exit 1; }
# Remove the download caches so each serve folder holds only the adapter files.
rm -rf $D/serve/*/.cache
nohup $D/scripts/serve.sh > $D/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break; sleep 10; done
$D/scripts/run_all.sh > $D/run_all.log 2>&1
pkill -f "vllm serve Qwen/Qwen3-8B"; sleep 20
sudo systemctl start tunecheck-agents-model
echo "=== pipeline done $(date -u +%FT%TZ)"
