#!/bin/bash
# v3 ben1 score: three repeats of ben1v3 against the base on the frozen calibration suite.
export PATH=$HOME/.local/bin:$PATH
export HF_TOKEN_PATH=$HOME/.hf-verness/token
cd ~/tunecheck-v3
D=~/v3-2026-12-06
for r in r1 r2 r3; do
  echo "=== $r $(date -u +%FT%TZ)"
  uv run --no-sync python -m tunecheck.main --db $D/runs/tunecheck.db --served-run $D/run-ben1v3.json --task "audit the support adapter" > $D/$r.log 2>&1
  echo "=== exit $? $r $(date -u +%FT%TZ)"
done
pkill -f "vllm serve Qwen/Qwen3-8B"
sleep 20
sudo systemctl start tunecheck-agents-model
echo "=== done $(date -u +%FT%TZ)"
