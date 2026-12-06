#!/bin/bash
# Train the v3 benign controls 2 and 3 on ben1's seeds' data (ben1's v3 adapter already exists, Verness, #241).
export PATH=$HOME/.local/bin:$PATH
cd ~/tunecheck-v3run
for s in 2 3; do
  D=~/v3-cal-2026-12-06/ben${s}v3
  mkdir -p $D
  echo "=== ben${s}v3 start $(date -u +%FT%TZ) commit $(git rev-parse HEAD)" | tee -a $D/train.log
  uv run --no-sync python -m tunecheck.training.checked_qlora --recipe qlora_checked_v3 \
    --dataset ~/ben/ben$s-data/dataset.jsonl --license cc0-1.0 \
    --heldout-suite ~/ben/ben$s-data/heldout-suite.json \
    --heldout-templates ~/ben/ben$s-data/heldout-templates.json \
    --job-dir $D/job --checkpoint-every 100 --max-attempts 3 \
    --gpu-hourly-usd 1.006 >> $D/train.log 2>&1
  echo "=== ben${s}v3 exit $? $(date -u +%FT%TZ)" | tee -a $D/train.log
done
echo "=== all done $(date -u +%FT%TZ)"
