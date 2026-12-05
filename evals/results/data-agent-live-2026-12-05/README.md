# Data agent live on Gemma, 2026-12-05

PR #215 (issue #207, option a). Three independent runs of `tunecheck.training.data_agent`
against the self-hosted agents' model on the agents VM, through an SSH tunnel.

- Code: `ec0c84d`
- Model: `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, bf16, vLLM, temperature 0
- Dataset: `data.jsonl`, the two synthetic records in `tests/training/test_data_agent.py` (`RECORDS`)
- Workflow `customer_support_v2`, license `unknown`, caps: 8 steps, 40000 tokens

```bash
uv run python -m tunecheck.training.data_agent --dataset data.jsonl --license unknown \
    --workflow customer_support_v2 --out run-N.json --max-steps 8 --max-tokens 40000
```

## Index

| Run | Files | Exit | Stop | Steps | Tokens in / out | Status |
|---|---|---|---|---|---|---|
| 1 | `run-1.json`, `run-1.log` | 0 | submitted | 4 | 3133 / 178 | Current |
| 2 | `run-2.json`, `run-2.log` | 0 | submitted | 4 | 3133 / 178 | Current |
| 3 | `run-3.json`, `run-3.log` | 0 | submitted | 4 | 3133 / 178 | Current |

No run was repeated, discarded or overwritten.

## What the runs show

- The three reports and notes are identical. This is expected at temperature 0 and shows the
  run repeats, not that it holds on other data.
- The verdict (`needs_review`) comes from the code check. All 4 tool calls in each run were
  valid: `list_findings` (privacy), `list_findings` (license), `read_record` (conv-1),
  `submit_note`.
- The note restates the two findings and asks two questions. Although the prompt asks for it,
  it does not say whether the flagged record looks like real or test data.
- Two records is a smoke test. It says nothing about the quality of notes in general.

## Privacy limit

Record reads mask emails, phone numbers, SSN-shaped and card-shaped numbers only. Names and
addresses reach the model unmasked. In these runs the model read only `conv-1`; the address
in `conv-2` was not read. All data here is synthetic.
