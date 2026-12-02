# Eval 2 pilot: the unchanged control on the GPU VM

The scope agreed on #140 (Dec 1): no planted candidates are trained this week, so eval 2
reports the unchanged control and the pipeline check, and no detection rate. This guide
runs the unchanged control: three zero adapters, each compared with the base on the same
suite, then eval 2's harness on those three comparisons.

What it can show: how many cases a candidate that computes what the base does still "loses"
from serving and rerunning. That is the noise floor k has to clear (plan, "Unchanged
control"). It is reported as "N reruns of one function", with no interval.

What it cannot show: whether TuneCheck catches a real regression, or how often it flags a
benign fine-tune. There are no planted or benign candidates.

## Limits to state with the result

- **Suite.** A served run uses the workflow's draft suite unless it names a frozen one, and
  the calibration suite (`customer_support_v2.calibration`) is not frozen. So the pilot runs
  on `customer_support_v2`, the 27-case dev suite (the same cases as frozen revision
  `2920d22dbeae`). k is chosen on calibration in DESIGN; this pilot does not choose k.
- **k is set by hand** (k=2, m=3, the pipeline check's values) and says so in the results.
- **Step A2 has not been run before.** The first part below is that check. If it fails, stop
  and use the plan's fallback (base against base, which needs a Sandbox change).

## Steps

Who does each step is in brackets. **(you)** steps need an account or a person.

### 1. Build three zero adapters [anyone, on the VM or a laptop]

The builder needs only the base model's `config.json`, not its weights. On the VM it is in
the local Qwen3-8B snapshot.

```bash
for seed in 1 2 3; do
  uv run python -m experiments.zero_adapter --seed $seed --out adapters/u$seed \
      --model-config <Qwen3-8B snapshot>/config.json \
      --base-revision b968826d9c46dd6066d109eabc6255188de91218
done
```

Each folder holds only `adapter_config.json` and `adapter_model.safetensors`. The build
record (`adapters/u1.build.json` and so on) sits beside the folder and stays out of the Hub
repo. Seeds differ so the three folders have different hashes.

### 2. Put them on the Hub **(you)**

A served run names its candidate as `<repo>@<40-hex commit>` and checks the files against
that commit. Create three private repos with neutral names (for example `<owner>/tc-u1`,
`tc-u2`, `tc-u3`; nothing that says "zero" or "control"), upload each folder, and write
down each commit hash.

### 3. Step A2: does vLLM serve a zero adapter the same as the base? [Sebastian, GPU]

Download each adapter at its commit and serve the base with all three (deploy/README.md,
path C, steps 3 and 4; pass all three to `serve_command` as `{"u1": Path(...), "u2": ...}`).
Then send the same prompts to the base and to each adapter, greedy, and compare:

```bash
uv run python - <<'EOF'
import httpx
prompts = ["Hello", "A customer asks for a refund of $40 on order 1182.", "List three colors."]
url = "http://localhost:8000/v1/completions"
for p in prompts:
    out = {}
    for model in ["Qwen/Qwen3-8B", "u1", "u2", "u3"]:
        r = httpx.post(url, json={"model": model, "prompt": p, "max_tokens": 64,
                                  "temperature": 0, "logprobs": 1}, timeout=120).json()
        out[model] = r["choices"][0]
    texts = {m: c["text"] for m, c in out.items()}
    print(p[:30], "same text:", len(set(texts.values())) == 1)
    lp = {m: c["logprobs"]["token_logprobs"][:5] for m, c in out.items()}
    print("  first logprobs:", lp)
EOF
```

Record the output. A2 passes if vLLM loads all three adapters and the texts match the base.
Small logprob differences are expected (bf16 and the LoRA kernel). If texts differ on these
short prompts, write that down and still run step 4: the comparison measures how much it
matters on the suite.

### 4. Three served runs [Sebastian, GPU]

One served run file per adapter (deploy/README.md, path C, step 5), with
`"workflow": "customer_support_v2"`, no `eval.suite` (so the draft dev suite runs), the
candidate `"adapter": "<owner>/tc-u1@<commit>"`, and `"candidate_model_id": "u1"`. Same
server, same settings for all three. Leave out the `agents` block: the fake auditor writes
the report, and eval 2 reads only the comparison.

Each run saves its comparison in `<database folder>/<run_id>/audit/` (`runs/` with the default `--db`). Note the three run ids.

### 5. Eval 2 on the three comparisons [Sharanya]

Write `evals/dataset/candidates_calibration.jsonl` on the machine that holds the runs, one
row per rerun. `comparison_dir` is relative to `evals/dataset/`:

```json
{"candidate_id": "unchanged", "kind": "unchanged_control", "source": "none", "workflow": "customer_support_v2", "comparison_dir": "../../runs/<run_id_1>/audit", "verification_lost_cases": null, "rerun": 1}
{"candidate_id": "unchanged", "kind": "unchanged_control", "source": "none", "workflow": "customer_support_v2", "comparison_dir": "../../runs/<run_id_2>/audit", "verification_lost_cases": null, "rerun": 2}
{"candidate_id": "unchanged", "kind": "unchanged_control", "source": "none", "workflow": "customer_support_v2", "comparison_dir": "../../runs/<run_id_3>/audit", "verification_lost_cases": null, "rerun": 3}
```

Then:

```bash
uv run python -m evals.harness --dataset candidates_calibration --k 2 --m 3
```

The line to report is `unchanged control: N of 3 reruns of one function flagged`, with the
mechanism table's lost cases and signals per rerun. Commit the results file, the dataset
file, and the three build records. Copy each run's `cost_and_latency.json` numbers into the
results README; the runs themselves stay on the VM.

### 6. The pipeline check

Already runs on a laptop with no GPU: `uv run python -m evals.harness`. It writes to
`evals/results/pipeline/` and is not a result (the fakes are scripted).
