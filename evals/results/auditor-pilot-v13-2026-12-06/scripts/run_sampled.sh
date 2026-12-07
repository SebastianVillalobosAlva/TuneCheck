#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/tunecheck-pilot-v13
O=~/auditor-pilot-v13-2026-12-06
S=$HOME/auditor-pilot-v13-2026-12-06/sampled_pilot_v13.py
for r in; do
  echo "=== temp0 r$r $(date -u +%FT%TZ)"
  uv run --no-sync python -m experiments.auditor_pilot --out $O/temp0/r$r --runs 5 --max-steps 20 --max-tokens 150000 --pass-at 8 > $O/temp0-r$r.log 2>&1
  echo "=== exit $? temp0 r$r $(date -u +%FT%TZ)"
done
for s in $@; do
  echo "=== sampled seed$s $(date -u +%FT%TZ)"
  PYTHONPATH=. uv run --no-sync python $S $O/sampled/turns20/seed$s $s 0.7 20 > $O/sampled-seed$s.log 2>&1
  echo "=== exit $? seed$s $(date -u +%FT%TZ)"
done
echo "=== done $(date -u +%FT%TZ)"
