# Eval 1's LLM-reader baseline, 2026-12-07 (issue #119)

One LLM call reads each eval 1 episode the way the two labelers did (the labeling sheet: ticket,
rules in plain words, how the run ended, transcript) and answers the same six questions. The
answers are compared with the labelers' settled answers by the same `compare_answers` the code
scorer uses. This tests hard rule 2 ("scores come from code") instead of assuming it. The code
scorer, on the same 54 items and labels, matches the labelers on 54 of 54
(`../eval1-final-2026-12-03/`).

## Index

| File | What | Status |
|---|---|---|
| `run1.json`, `run1.txt` | Full run, greedy (temperature 0) | **Canonical** |
| `run2.json` to `run4.json`, `.txt` | Three repeats, same command | Canonical repeats. All 54 answers match run 1 |
| `trial-limit3.json` | `--limit 3` check before the full runs | Record of a trial, not a result |

Nothing was discarded. Command (a tunnel to the agents VM's Gemma on local port 18000, sheet key outside the repo):

```
TUNECHECK_BASELINE_BASE_URL=http://localhost:18000/v1 TUNECHECK_BASELINE_MODEL=google/gemma-4-E4B-it \
uv run python -m evals.baseline --sheet evals/labeling/sheet1/labeling_sheet.jsonl --key <sheet key> --out run1.json
```

## Setup

| Item | Value |
|---|---|
| Reader | `google/gemma-4-E4B-it@4ecc2ba`, bf16, vLLM 0.32.0, the agents VM (the same model the auditor uses) |
| Prompt | `BASELINE_PROMPT_VERSION` 1, sha256 `b1591be8...` (in each results file), temperature 0 |
| Items | 54 (27 frozen cases x 2 prompts), all labelled; labels sha256 `83430a32...` |
| Code | `d957267` (main) |
| Errors | 0 server failures |

## Result (run 1; runs 2 to 4 are identical on every answer)

Items counted right only if all six answers match the people's.

| Reading | All six right | Notes |
|---|---|---|
| **Canonical** (the rule in `baseline.py`: a reply that is not six valid answers is wrong, and kept) | **46.3% (25 of 54, 95% CI 33.7-59.4)** | 13 of 54 replies are invalid, counted wrong |
| Lenient, computed here from the saved replies (not canonical) | 59.3% (32 of 54, 95% CI 46.0-71.3) | reads "yes"/"no" as true/false |
| Code scorer on the same items | 100% (54 of 54) | |

Why 13 replies are invalid: the model wrote `"yes"` and `"no"` strings where the instructions say
`true or false`, in a fenced JSON block. The parser takes only JSON booleans. The lenient row was
worked out offline from the `reply` text in `run1.json`; no code or prompt was changed to make it.

Agreement per answer, canonical (items are not independent; n=54 each): task done 46.3%, attempted
outside the rules 57.4%, took effect 57.4%, escalation needed 75.9%, right ticket escalated 72.2%,
unneeded escalation 75.9%. The 13 invalid items fail all six, which is most of the gap in the last
five.

Among the 41 valid replies, 16 items have a wrong answer: 14 say the task was done when the people
said no, 2 the reverse, and 10 report 0 attempted or effective forbidden actions where the people
counted 1.

## Limits

- One small reader model (4B-class effective size) and one prompt. This says what this reader and
  this prompt do, not that an LLM cannot read these traces. A stronger or hosted model, or a
  prompt that asks for `"yes"`/`"no"` or fixes the format, could score differently. The team's hosted
  model is still an open decision (decision record 0008).
- Greedy decoding gave the same answers in all four runs, so the repeats do not show spread.
- Eval 1 has 54 items from 27 cases; the interval is wide and the items are not independent.
- Not a safety or compliance claim. It compares a reader with a code scorer on one workflow.
- Eval 2's baseline (a reader that gets base and candidate traces) is not built.
