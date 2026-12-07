#!/bin/bash
# v3 calibration controls: each against the base on the frozen calibration suite, greedy, fake auditor.
# u11-13 once each (three different zero adapters), ben2v3 and ben3v3 three repeats each.
export PATH=$HOME/.local/bin:$PATH
export HF_TOKEN_PATH=$HOME/.hf-sebastian/token
cd ~/tunecheck-v3run
D=~/v3-cal-2026-12-06
for job in u11:1 u12:1 u13:1 ben2v3:1 ben2v3:2 ben2v3:3 ben3v3:1 ben3v3:2 ben3v3:3; do
  c=${job%%:*}; n=${job##*:}
  echo "=== $c rep$n $(date -u +%FT%TZ)"
  uv run --no-sync python -m tunecheck.main --db $D/runs/tunecheck.db --served-run $D/run-$c.json --task "audit the support adapter" > $D/$c-rep$n.log 2>&1
  echo "=== exit $? $c rep$n $(date -u +%FT%TZ)"
done
echo "=== done $(date -u +%FT%TZ)"
