#!/bin/bash
cd "<snapshot of the commit>"
export PYTHONPATH="<snapshot of the commit>/src:<snapshot of the commit>"
export TUNECHECK_BUILDER_BASE_URL=http://127.0.0.1:18000/v1 TUNECHECK_BUILDER_MODEL=google/gemma-4-E4B-it TUNECHECK_BUILDER_REVISION=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c TUNECHECK_BUILDER_QUANTIZATION=bf16
run() { "python" evals/results/builder-pilot-2026-12-04/run_pilot.py run --out "<output folder>" --commit 9f8f348160797cef858fa6260e070ed86427eb75 --workflow "$1" --target "$2" --temperature "$3" --repeats "$4" --max-steps "$5" --max-tokens "$6" || echo "FAILED $*"; }
for T in 0 0.7; do
  N=3; [ $T = 0 ] || N=5
  run customer_support_v2 9 $T $N 30 250000
  run it_access_v1 9 $T $N 30 250000
  run customer_support_v2 27 $T $N 60 600000
  run it_access_v1 25 $T $N 60 600000
done
echo ALL DONE
