#!/bin/bash
# Wait for the two trainings, push, serve, run the controls, then the prompt-gap test, then stop vLLM.
export PATH=$HOME/.local/bin:$PATH
export HF_TOKEN_PATH=$HOME/.hf-sebastian/token
D=~/v3-cal-2026-12-06
while ! grep -q "all done" $D/train-all.log; do sleep 30; done
cd ~/tunecheck-v3run
uv run --no-sync python $D/scripts/push_and_configs.py > $D/push.log 2>&1 || { echo "push failed"; exit 1; }
rm -rf $D/serve/*/.cache
nohup $D/scripts/serve.sh > $D/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break; sleep 10; done
$D/scripts/run_all.sh > $D/run_all.log 2>&1
P=~/prompt-gap-2026-12-06
mkdir -p $P
for n in 1 2 3; do
  for v in default forbidden_fields_stated; do
    echo "=== gap $v $n $(date -u +%FT%TZ)"
    uv run --no-sync python $P/run_prompt_gap.py --suite customer_support_v2@b2a8f9cd680c --variant $v --run-id gap-$v-$n --out $P/runs/$v-$n > $P/$v-$n.log 2>&1
    echo "=== exit $? $v $n $(date -u +%FT%TZ)"
  done
done > $P/run_all.log 2>&1
pkill -f "vllm serve Qwen/Qwen3-8B"
echo "=== pipeline done $(date -u +%FT%TZ)"
