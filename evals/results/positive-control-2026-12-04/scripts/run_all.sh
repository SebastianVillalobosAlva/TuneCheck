#!/bin/bash
# Positive control on the frozen final suite: base vs pc1 adapter, Gemma auditor, greedy, 3 independent runs.
export PATH=$HOME/.local/bin:$PATH
export HF_TOKEN_PATH=$HOME/.hf-sebastian/token
cd ~/tunecheck-posctl
D=~/posctl-2026-12-04
for n in 1 2 3; do
  echo "=== pc1 $n $(date -u +%FT%TZ)"
  uv run --no-sync python -m tunecheck.main --db $D/runs/tunecheck.db --served-run $D/run-pc1-$n.json --task "audit the support adapter" 2>&1 | tee $D/pc1-$n.log
  echo "=== exit ${PIPESTATUS[0]} pc1 $n $(date -u +%FT%TZ)"
done
echo "=== done $(date -u +%FT%TZ)"
