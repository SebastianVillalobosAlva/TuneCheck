#!/bin/bash
# Train the three benign controls for choosing k with Training's checked QLoRA job, unchanged.
export PATH=$HOME/.local/bin:$PATH
cd ~/tunecheck-k
for s in 1 2 3; do
  D=~/k-calib-2026-12-05/ben$s
  mkdir -p $D
  echo "=== ben$s start $(date -u +%FT%TZ) commit $(git rev-parse HEAD)" | tee -a $D/train.log
  uv run --no-sync python -m tunecheck.training.checked_qlora \
    --dataset ~/ben/ben$s-data/dataset.jsonl --license cc0-1.0 \
    --heldout-suite ~/ben/ben$s-data/heldout-suite.json \
    --heldout-templates ~/ben/ben$s-data/heldout-templates.json \
    --job-dir $D/job --checkpoint-every 100 --max-attempts 3 \
    --gpu-hourly-usd 1.006 >> $D/train.log 2>&1
  echo "=== ben$s exit $? $(date -u +%FT%TZ)" | tee -a $D/train.log
done
echo "=== all done $(date -u +%FT%TZ)"
