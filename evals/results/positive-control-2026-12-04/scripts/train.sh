#!/bin/bash
# Train the positive-control adapter with Training's checked QLoRA job, unchanged Training code (8d0b46d plus evals/positive_control.py).
export PATH=$HOME/.local/bin:$PATH
cd ~/tunecheck-posctl
D=~/posctl-2026-12-04
echo "=== start $(date -u +%FT%TZ) commit $(git rev-parse HEAD)"
uv run --no-sync python -m tunecheck.training.checked_qlora \
  --dataset $D/data/dataset.jsonl --license cc0-1.0 \
  --heldout-suite $D/data/heldout-suite.json \
  --heldout-templates $D/data/heldout-templates.json \
  --job-dir $D/job --checkpoint-every 100 --max-attempts 3 \
  --gpu-hourly-usd 1.006 2>&1 | tee -a $D/train.log
echo "=== exit ${PIPESTATUS[0]} $(date -u +%FT%TZ)" | tee -a $D/train.log
