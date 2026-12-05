#!/bin/bash
# k calibration: each control against the base on the frozen calibration suite, greedy, fake auditor.
export PATH=$HOME/.local/bin:$PATH
export HF_TOKEN_PATH=$HOME/.hf-sebastian/token
cd ~/tunecheck-k
D=~/k-calib-2026-12-05
for c in u11 u12 u13 ben1 ben2 ben3; do
  echo "=== $c $(date -u +%FT%TZ)"
  uv run --no-sync python -m tunecheck.main --db $D/runs/tunecheck.db --served-run $D/run-$c.json --task "audit the support adapter" > $D/$c.log 2>&1
  echo "=== exit $? $c $(date -u +%FT%TZ)"
done
echo "=== done $(date -u +%FT%TZ)"
