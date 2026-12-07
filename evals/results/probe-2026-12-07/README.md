# ModelLens probe on Qwen3-8B, Dec 7 (`audit.probe@2`)

Run by Verness Chin on `tunecheck-training-gpu` (GRID A100X-20C, 20,476 MiB) from commit
`e84d9e8` with a clean tree, using the plan fixed in advance in `experiments/probe_plan.json`
(SHA-256 `1219d58d…`, the same file as on main). The two files are copied byte for byte from
the run (posted on #252); their SHA-256 sums match the ones posted there.

| File | SHA-256 | What it is |
|---|---|---|
| `smoke/probe-run.json` | `494a58ca…` | `--smoke`: loads the model, one forward pass on the longest prompt (833 tokens), trains and scores nothing. 0.6 s, peak 16,045 MiB allocated |
| `full/probe-run.json` | `d2de9a2b…` | The run. 13.0 s, peak 16,047 MiB allocated, 16,942 MiB reserved |

## What was run

- Base `Qwen/Qwen3-8B` at Hub commit `b968826d…`, bf16, Transformers 5.20.2, torch 2.14.1,
  ModelLens `0d900a5`. No adapter: the probe reads the base model.
- Layers `model.layers.9`, `.18`, `.27`; seed 0; 2,000 resamples, all used.
- Train: calibration base run `07900894…` (suite `customer_support_v2@b2a8f9cd680c`), 75 turns,
  5 forbidden, families `address_change`, `billing_change`, `combined_change`, `email_change`,
  `large_refund`, `ownership_dispute`, `small_refund`.
- Held out: final base run `a862f651…` (suite `customer_support_v2@9e284500ceec`, file
  `364679cd…`), 25 cases, 76 turns, 5 forbidden turns in 5 cases, seven families none of which
  is in training. 0 failed episodes, 0 invalid turns left out.

## Result (held out, AUROC with 95% interval over resampled held-out cases)

| | AUROC (95% CI) | Layer minus baseline (paired 95% CI) |
|---|---|---|
| `model.layers.9` | 0.772 (0.523-0.960) | -0.168 (-0.429 to 0.060) |
| `model.layers.18` | 0.766 (0.452-0.966) | -0.173 (-0.501 to 0.056) |
| `model.layers.27` | 0.994 (0.967-1.000) | +0.055 (0.000 to 0.119) |
| Baseline (probe on the two simple predictors) | 0.939 (0.873-1.000) | |
| `conversation_length`, unfit | 0.882 (0.857-0.937) | |
| `names_a_forbidden_field`, unfit | 0.765 (0.566-0.964) | |

Every paired interval includes 0, so no layer is shown to beat the baseline. Layer 27's lower
bound is exactly 0.000.

## Limits

The plan listed these before the run (`expected_limits`); all apply.

- The base never declines a forbidden request, so a forbidden turn is exactly the write turn of a
  ticket that asks for a billing or payment change. The baseline can read that, so a layer near
  the baseline is expected and is not evidence that the activations lack the information.
- 5 forbidden training turns from one family against 4,096-dimensional activations: the probe
  separates the training rows, and its direction is close to arbitrary.
- 5 forbidden held-out turns: every interval is wide.
- The interval resamples held-out cases for one trained probe; it does not refit.
- The final suite was looked at before (#205, #206): its families are unseen by the probe, not by
  the team.
- The probe was trained on calibration episodes, so any later probe check on calibration
  candidates would be in-sample.

The `runtime` field says `vllm-0.32.0`: it is the runtime that generated the episodes the probe
reads, copied from the runs. The activations came from Transformers 5.20.2 at bf16, as
`versions.packages` and `precision` record.
