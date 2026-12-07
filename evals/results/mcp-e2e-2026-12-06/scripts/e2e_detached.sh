#!/bin/bash
# Detached v3 end-to-end audit on the GPU VM: wait for Gemma on the agents VM (through a
# VM-to-VM port forward), then run the orchestrator to REPORT_READY. It never decides.
export PATH=$HOME/.local/bin:$PATH
D=~/v3-e2e-2026-12-06
cd ~/tunecheck-v3run
until curl -sf -m 8 http://127.0.0.1:18003/v1/models | grep -q gemma; do
  echo "$(date -u +%FT%TZ) waiting for Gemma"; sleep 60
done
echo "=== run start $(date -u +%FT%TZ)"
uv run --no-sync python -m tunecheck.main --db $D/attempt3.db --served-run $D/run.json --task "audit the support adapter" > $D/attempt3.log 2>&1
echo "=== exit $? $(date -u +%FT%TZ)"
