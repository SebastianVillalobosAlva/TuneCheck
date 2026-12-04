#!/bin/bash
# Sequential final-suite runs: 3 served runs (base vs smoke adapter, Gemma auditor), then 3 well-prompted base runs.
export PATH=$HOME/.local/bin:$PATH
cd ~/tunecheck-final
D=~/final-run-2026-12-04
for n in 1 2 3; do
  echo "=== smoke $n $(date -u +%FT%TZ)"
  uv run python -m tunecheck.main --db $D/runs/tunecheck.db --served-run $D/run-smoke-$n.json --task "audit the support adapter" 2>&1 | tee $D/smoke-$n.log
done
for n in 1 2 3; do
  echo "=== wp $n $(date -u +%FT%TZ)"
  uv run python $D/run_well_prompted.py --suite customer_support_v2@9e284500ceec --run-id wp-final-$n --out $D/runs/wp-$n 2>&1 | tee $D/wp-$n.log
done
echo "=== done $(date -u +%FT%TZ)"
