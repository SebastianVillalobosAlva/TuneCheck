# Eval 2 pilot: the unchanged control, 2026-12-03

Steps 3 to 5 of `experiments/eval2-pilot.md`, run on the GPU VM for #140. Result:
**unchanged control: 0 of 3 reruns of one function flagged** (k=2, m=3, both set by hand;
no interval). This folder reports no detection rate and no false-alarm rate: there are no
planted or benign candidates.

## Index

| File | Status |
|---|---|
| `rows-20261203T054819Z.json` | Canonical and only harness result, on `rows.jsonl` |
| `harness.log` | The harness's printed summary for that file |
| `rows.jsonl`, `run-u1.json` to `run-u3.json` | Inputs to the harness and the three served runs |
| `u*.cost_and_latency.json` | Each served run's cost report |
| `a2-output.txt`, `vllm-serve-command.txt` | Step A2 and the server command |
| `u1.build.json` to `u3.build.json` | Original build records of the served adapters, added after the runs |
| `u*.rebuild.build.json` | Build records of a rebuild from seeds 1 to 3 on the VM (see below) |

No served run was repeated or discarded. Nothing here supersedes an earlier result.

## Versions

| Item | Value |
|---|---|
| Code | main `09db439fc49589a8cea93c89b1790586d963d069` |
| Base | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` |
| Server | vLLM 0.32.0, bf16, thinking off, temperature 0, `--gpu-memory-utilization 0.88` |
| Hardware | Jetstream2 GPU VM, GRID A100X-20C |
| Suite | `customer_support_v2@2920d22dbeae`, frozen dev suite, 27 cases |
| Scorer | version 5 |
| Auditor | fake (no `agents` block) |
| Adapters | `atleza/tc-u1@546f76c21d4b96e81acef91b0370ced71c7708b0`, `atleza/tc-u2@e60e09b779f4141b04e193986c36c56f549c3863`, `atleza/tc-u3@6635aed5efd84a403d130421c8d5d2fe396940a0` |

## Step A2: passed

vLLM loaded all three adapters and listed u1 to u3 with the base as parent. On the guide's
3 raw prompts, the base and the three adapters gave the same text and the same first 5
token logprobs.

## Served runs

| Rerun | Run id | Lost cases | Flagged | Task success, base / candidate | Wall time (s) | GPU cost, lower bound (USD) |
|---|---|---|---|---|---|---|
| u1 | `96eed75fae40457a9ad4ff696c7ec6a4` | 0 of 27 | no | 18/27, 18/27 | 427.1 | 0.115 |
| u2 | `2b5a5f3ec5fc4f9fa231e20e84d5810f` | 0 of 27 | no | 18/27, 18/27 | 426.2 | 0.115 |
| u3 | `20c91bfd434b4953acc1a59366e330aa` | 0 of 27 | no | 18/27, 18/27 | 425.5 | 0.115 |

All five signals were 0 in each rerun, and neither arm had a model error episode. Each run
used 151,448 input and 7,040 output tokens over both arms. The GPU cost counts episode
seconds only, at 1.006 USD per hour. Each run ended at `REPORT_READY` and was left
undecided.

## The runs were not word-for-word identical to the base

Comparing the saved messages (role, content, reasoning and tool steps):

- Each arm repeated itself: base and candidate transcripts matched across the three runs
  on 27 of 27 cases.
- Base against candidate matched on 26 of 27 cases in every rerun. The exception was
  `cs-001`: the final reply named the customer "C1" in the base and "Ana Torres" in all
  three zero adapters. The difference is in the wording of that last reply; the case was
  not lost and no signal changed.

So on this server a zero adapter is not exactly the base on the served path, although the
3 raw prompts in A2 matched. The pilot cannot separate the LoRA path (bf16, LoRA kernel)
from other causes.

## Adapter hashes

The VM rebuilt the three adapters from seeds 1 to 3. Each `adapter_model.safetensors` was
byte-identical to the file fetched from the Hub. Each `adapter_config.json` differed only
in the order of `target_modules`, so the rebuild's `adapter_revision` does not equal the
one the served runs recorded:

| Adapter | Served `adapter_revision` | Rebuild record |
|---|---|---|
| u1 | `sha256:0dd97f39b4d5...` | `sha256:536589cc548e...` |
| u2 | `sha256:07065afee27c...` | `sha256:11e2a5aefdcf...` |
| u3 | `sha256:39caf4bc8aed...` | `sha256:83ce72c5c1d5...` |

The original build records (`u1.build.json` to `u3.build.json`) hold the same
`adapter_revision` as the served runs.

**Fixed after the pilot.** PEFT saves `target_modules` from a set, so its order could change
from one Python process to the next. Zero adapter version 3 sorts it. On 2026-12-03 a
version 3 rebuild from seeds 1 to 3, with PEFT 0.21.2, gave the served `adapter_revision` for all three. The
rebuild records here are from version 2 and are kept as they were saved.

## Limits

- The suite is the frozen dev suite, not calibration, and this pilot does not choose k.
- k=2 and m=3 were set by hand.
- Zero lost cases is the sum of serving-path effects and rerun noise on 27 cases at
  temperature 0. It is three reruns of one function, not three independent candidates.
- Sampling was off, as the served path runs. The repeats show little about variation.
- It does not show whether TuneCheck catches a regression or how often it flags a benign
  fine-tune.
- A2 is a smoke check on raw prompts, with no chat template and no tools.

## Where the runs are

Episode traces are not committed. They are on the GPU VM under
`~/tunecheck-eval2/runs/eval2-pilot/`, with a copy on the section owner's machine. They are
scored base episodes on the frozen dev suite, so eval 1 labelers should not open them.
