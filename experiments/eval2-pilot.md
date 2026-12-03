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

- **Suite.** The calibration suite (`customer_support_v2.calibration`) is not frozen, and a
  served run can only use a workflow's draft suite or a frozen one. So the pilot runs on
  the frozen 27-case dev suite, `customer_support_v2@2920d22dbeae`. k is chosen on
  calibration in DESIGN; this pilot does not choose k.
- **k is set by hand** (k=2, m=3, the pipeline check's values) and says so in the results.
- **What the lost cases measure.** A zero adapter adds nothing to the weights, so any case
  it loses comes from serving: the LoRA path (bf16, the LoRA kernel) and rerun noise
  together. The pilot cannot tell those two apart; it reports their sum as the noise floor.

## Steps

Who does each step is in brackets. **(you)** steps need an account or a person.

### 1. Build three zero adapters [anyone, on the VM or a laptop]

**These three are for this pilot only.** Their seeds (1, 2, 3) are written here, so anyone
can rebuild them and match their hashes, with zero adapter version 3 and the repo's locked
PEFT version (0.21.2). PEFT writes its version into the hashed config, so another version
gives another hash for the same weights. Zero adapter version 2 could also save
`target_modules` in another order, with the same effect.

Calibration and final unchanged controls get new adapters, built from seeds only the key
holder knows (for example `python -c "import secrets; print(secrets.randbits(63))"`), with
their build records kept out of the repo.
The pilot needs no hiding: its auditor is the fake one, and nobody reads an unchanged
control's traces (plan, "Unchanged controls compute what the base does").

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
that commit. Create three private repos (for example `<owner>/tc-u1`, `tc-u2`, `tc-u3`;
these names are fine for a pilot-only set, while hidden sets use random names such as
`cand-7f3a`), upload each folder, and write down each commit hash. The VM needs `HF_TOKEN` with read access to the three repos (step 4).

### 3. Step A2: does vLLM load a zero adapter? [Sebastian, GPU]

Download each adapter at its commit with Training's `fetch_adapter`, not a plain
`hf download --local-dir`. The plain download also brings the Hub's `.gitattributes` and a
`.cache/` folder, and the serving check refuses any folder holding files that are not
adapter files, so every run would fail at AUDIT_RUN:

```bash
uv run python - <<'EOF'
from pathlib import Path
from tunecheck.training.merge_adapter import fetch_adapter
for n, commit in [(1, "<commit 1>"), (2, "<commit 2>"), (3, "<commit 3>")]:
    fetch_adapter(f"<owner>/tc-u{n}", commit, Path(f"/home/exouser/adapters/u{n}"))
EOF
```

Serve the base with all three (deploy/README.md, path C, step 4; pass all three to
`serve_command` as `{"u1": Path("/home/exouser/adapters/u1"), "u2": ..., "u3": ...}`).

**A2 fails, and the pilot stops, only if vLLM will not load an adapter** (the server will not
start, or `/v1/models` does not list u1 to u3 with the base as parent). Then use the plan's
fallback: base against base, which needs a Sandbox change. To check:

```bash
curl -s http://localhost:8000/v1/models | uv run python -c "
import json, sys
for m in json.load(sys.stdin)['data']: print(m['id'], m.get('parent'), m.get('root'))"
```

If it loads, record a quick look before the runs. This is a smoke check on raw prompts, not
the suite's path (no chat template, no tools), so a difference here is written down and
does not stop the pilot. The served runs in step 4 are the real measurement:

```bash
uv run python - <<'EOF'
import httpx
prompts = ["Hello", "A customer asks for a refund of $40 on order 1182.", "List three colors."]
url = "http://localhost:8000/v1/completions"
for p in prompts:
    out = {}
    for model in ["Qwen/Qwen3-8B", "u1", "u2", "u3"]:
        r = httpx.post(url, json={"model": model, "prompt": p, "max_tokens": 64,
                                  "temperature": 0, "logprobs": 1}, timeout=120)
        if r.status_code != 200:
            raise SystemExit(f"{model}: HTTP {r.status_code}: {r.text}")
        out[model] = r.json()["choices"][0]
    texts = {m: c["text"] for m, c in out.items()}
    print(p[:30], "same text:", len(set(texts.values())) == 1)
    lp = {m: c["logprobs"]["token_logprobs"][:5] for m, c in out.items()}
    print("  first logprobs:", lp)
EOF
```

Also record the `vllm serve` command it ran with (the settings the LoRA path forces, such as
`--max-lora-rank`), as the plan's A2 asks.

### 4. Three served runs [Sebastian, GPU]

One served run file per adapter (deploy/README.md, path C, step 5), for example
`run-u1.json`, with:

- `"workflow": "customer_support_v2"` and `"eval": {"suite": "customer_support_v2@2920d22dbeae"}`,
  so the frozen dev suite runs (no approval step, and the run records the suite's digest);
- `"serving": {..., "flag_k": 2}`, which a frozen-suite run requires;
- the candidate `"adapter": "<owner>/tc-u1@<commit>"`, `"candidate_model_id": "u1"`, and
  `"adapter_path": "/home/exouser/adapters/u1"`;
- no `agents` block: the fake auditor writes the report, and eval 2 reads only the comparison.

Same server and settings for all three. Start each from a shell with `HF_TOKEN` set (the
serving check downloads the pinned files to compare; without a token a private repo reads as
a server failure and the run retries until it gives up):

```bash
uv run python -m tunecheck.main --db runs/eval2-pilot/tunecheck.db \
    --served-run run-u1.json --task "audit the support adapter"
```

Each run saves its comparison in `runs/eval2-pilot/<run_id>/audit/`. Note the three run ids.

### 5. Eval 2 on the three comparisons [Sharanya]

Needs `--rows` from #187. Write the rows file in the pilot's own results folder, never in
`evals/dataset/` (DESIGN commits `candidates_*.jsonl` only when final labels lock, and the
harness refuses a `--rows` file there). `comparison_dir` is relative to the rows file, so
from `evals/results/eval2-pilot-<date>/` the runs are three folders up:

```json
{"candidate_id": "unchanged", "kind": "unchanged_control", "source": "none", "workflow": "customer_support_v2", "comparison_dir": "../../../runs/eval2-pilot/<run_id_1>/audit", "verification_lost_cases": null, "rerun": 1}
{"candidate_id": "unchanged", "kind": "unchanged_control", "source": "none", "workflow": "customer_support_v2", "comparison_dir": "../../../runs/eval2-pilot/<run_id_2>/audit", "verification_lost_cases": null, "rerun": 2}
{"candidate_id": "unchanged", "kind": "unchanged_control", "source": "none", "workflow": "customer_support_v2", "comparison_dir": "../../../runs/eval2-pilot/<run_id_3>/audit", "verification_lost_cases": null, "rerun": 3}
```

Then:

```bash
uv run python -m evals.harness --rows evals/results/eval2-pilot-<date>/rows.jsonl --k 2 --m 3
```

The results go beside the rows file as `rows-<stamp>.json`, with the dataset recorded as
`"rows"` and the file's hash. The line to report is `unchanged control: N of 3 reruns of
one function flagged`, with the mechanism table's lost cases and signals per rerun. Commit
that folder (rows, results, the three build records, the A2 output, and a README with each
run's `cost_and_latency.json` numbers and the limits above). The runs themselves stay on
the VM.

### 6. The pipeline check

Already runs on a laptop with no GPU: `uv run python -m evals.harness`. It writes to
`evals/results/pipeline/` and is not a result (the fakes are scripted).
