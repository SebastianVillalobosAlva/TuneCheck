#!/bin/bash
# v3 calibration rerun of the five controls that failed the serving check (.cache in serve dirs): each control once against the base on the frozen calibration suite, as in k-calib (#224).
export PATH=$HOME/.local/bin:$PATH
export HF_TOKEN_PATH=$HOME/.hf-verness/token
D=~/v3-2026-12-06
mkdir -p $D/runs-cal $D/cal-logs
cd ~/tunecheck-v3
echo "=== start $(date -u +%FT%TZ) commit $(git rev-parse HEAD)"
nohup $D/serve-cal.sh > $D/cal-logs/vllm-r2.log 2>&1 &
for i in $(seq 1 90); do curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break; sleep 10; done
curl -sf http://127.0.0.1:8000/v1/models > /dev/null || { echo "=== vLLM did not come up"; pkill -f "vllm serve Qwen/Qwen3-8B"; sleep 20; sudo systemctl start tunecheck-agents-model; exit 1; }
echo "=== vLLM up $(date -u +%FT%TZ)"
for c in u21v3 u22v3 u23v3 ben2v3 ben3v3; do
  echo "=== $c $(date -u +%FT%TZ)"
  uv run --no-sync python -m tunecheck.main --db $D/runs-cal/tunecheck.db --served-run $D/run-$c.json --task "audit the support adapter" > $D/cal-logs/$c-r2.log 2>&1
  echo "=== exit $? $c $(date -u +%FT%TZ)"
done
pkill -f "vllm serve Qwen/Qwen3-8B"
sleep 20
sudo systemctl start tunecheck-agents-model
echo "=== done $(date -u +%FT%TZ)"
