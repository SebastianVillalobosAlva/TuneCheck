#!/bin/bash
# Detached v3 cost/latency benchmark on the GPU VM: serve base + v3 ben1 adapter, one try run, then a batch of 20. Fake auditor, like the Dec 1 batch. Never decides.
export PATH=$HOME/.local/bin:$PATH
D=~/v3-bench-2026-12-07
mkdir -p $D
cp ~/v3-final-2026-12-06/serve.sh $D/serve.sh
setsid nohup bash $D/serve.sh > $D/vllm.log 2>&1 &
echo "=== serve start $(date -u +%FT%TZ)"
until curl -sf -m 5 http://127.0.0.1:8000/v1/models | grep -q ben1v3; do sleep 10; done
echo "=== server ready $(date -u +%FT%TZ)"
cd ~/tunecheck-v3run
LABEL="Qwen3-8B bf16 + v3 ben1 adapter (rank 16), vllm-0.32.0, g3.large, fake auditor, 1.006 USD/h reference rate"
uv run --no-sync python -m benchmarks.run_batch --served-run $D/run.json --count 1 --task "audit the support adapter" --runs-dir $D/try --label "$LABEL (try)" --max-batch-usd 2 > $D/try.log 2>&1
echo "=== try exit $? $(date -u +%FT%TZ)"
uv run --no-sync python -m benchmarks.run_batch --served-run $D/run.json --count 20 --task "audit the support adapter" --runs-dir $D/batch --label "$LABEL" --max-batch-usd 5 --out $D/summary.json > $D/batch.log 2>&1
echo "=== batch exit $? $(date -u +%FT%TZ)"
