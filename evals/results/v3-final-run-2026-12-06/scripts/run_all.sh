#!/bin/bash
# Three independent greedy served runs of the v3 ben1 adapter vs the base on the frozen final suite, Gemma auditor.
export PATH=$HOME/.local/bin:$PATH
cd ~/tunecheck-v3run
D=~/v3-final-2026-12-06
for n in 1 2 3; do
  echo "=== v3 $n $(date -u +%FT%TZ)"
  uv run --no-sync python -m tunecheck.main --db $D/runs/tunecheck.db --served-run $D/run-v3-final.json --task "audit the support adapter" > $D/v3-$n.log 2>&1
  echo "=== exit $? v3 $n $(date -u +%FT%TZ)"
done
echo "=== done $(date -u +%FT%TZ)"
