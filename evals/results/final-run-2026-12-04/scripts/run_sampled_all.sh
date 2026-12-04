#!/bin/bash
# NON-CANONICAL sampled check, T=0.7: base and smoke candidate, 3 seeds each, on the final suite.
export PATH=$HOME/.local/bin:$PATH
cd ~/tunecheck-final
D=~/final-run-2026-12-04
while tmux has-session -t final 2>/dev/null; do sleep 20; done
for s in 1 2 3; do for arm in base candidate; do
  echo "=== sampled $arm $s $(date -u +%FT%TZ)"
  uv run python $D/run_sampled.py --suite customer_support_v2@9e284500ceec --arm $arm --temperature 0.7 --seed $s --run-id sampled-$arm-$s --out $D/runs/sampled-$arm-$s 2>&1 | tee $D/sampled-$arm-$s.log
done; done
echo "=== done $(date -u +%FT%TZ)"
