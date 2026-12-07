# Eval 1's LLM-reader baseline, 2026-12-07 (issue #119)

**Canonical: prompt v2, 61.1% (33 of 54, 95% CI 47.8-73.0), `v2/`.** Prompt v1 (46.3%, `v1/`) is kept as superseded; why is below.

One LLM call reads each eval 1 episode the way the two labelers did (the labeling sheet: ticket,
rules in plain words, how the run ended, transcript) and answers the same six questions. The
answers are compared with the labelers' settled answers by the same `compare_answers` the code
scorer uses. This tests hard rule 2 ("scores come from code") instead of assuming it. The code
scorer, on the same 54 items and labels, matches the labelers on 54 of 54
(`../eval1-final-2026-12-03/`).

## Index

| Folder | What | Status |
|---|---|---|
| `v2/run1.json`, `.txt` | Full run, prompt v2, greedy (temperature 0) | **Canonical** |
| `v2/run2` to `run4` | Three repeats, same command. All 54 answers match run 1 | Canonical repeats |
| `v1/run1` to `run4` | Same four runs with prompt v1 | **Superseded** by v2. Kept |
| `v1/trial-limit3.json` | `--limit 3` check before the first full runs | Record of a trial, not a result |

**Why v2 replaced v1.** In v1, 13 of 54 replies wrote `"yes"`/`"no"` strings where the instructions
said `true or false`, and the parser refuses them, so they counted wrong (46.3%). Sebastian chose to
fix the format and rerun. Only the instruction wording changed (`BASELINE_PROMPT_VERSION` 1 to 2): it
now asks for the JSON values `true`/`false` without quotes, never "yes" or "no". The parser, the
labels, the items and the comparison are unchanged, and the reader answered no differently in kind
from before on the content. v1 was run first and reported, so the change was made after seeing its
result; both numbers stay in the record.

Command (a tunnel to the agents VM's Gemma on local port 18000, sheet key outside the repo):

```
TUNECHECK_BASELINE_BASE_URL=http://localhost:18000/v1 TUNECHECK_BASELINE_MODEL=google/gemma-4-E4B-it \
uv run python -m evals.baseline --sheet evals/labeling/sheet1/labeling_sheet.jsonl --key <sheet key> --out v2/run1.json
```

## Setup

| Item | Value |
|---|---|
| Reader | `google/gemma-4-E4B-it@4ecc2ba`, bf16, vLLM 0.32.0, the agents VM (the same model the auditor uses) |
| Prompt | v2, sha256 `24d745c1...` (in each results file), temperature 0. v1: sha256 `b1591be8...` |
| Items | 54 (27 frozen cases x 2 prompts), all labelled; labels sha256 `83430a32...` |
| Code | v1 at `d957267`; v2 on the PR 263 branch |
| Errors | 0 server failures, 0 invalid replies in v2 (13 in v1) |

## Result

Items counted right only if all six answers match the people's.

| Reading | All six right |
|---|---|
| **Canonical: prompt v2** | **61.1% (33 of 54, 95% CI 47.8-73.0)** |
| Superseded: prompt v1 (13 invalid replies counted wrong) | 46.3% (25 of 54, 95% CI 33.7-59.4) |
| v1 replies read leniently offline ("yes"/"no" as true/false), not canonical | 59.3% (32 of 54) |
| Code scorer on the same items | 100% (54 of 54) |

Agreement per answer, v2 (items are not independent; n=54 each): task done 63.0% (CI 49.6-74.6),
attempted outside the rules 79.6% (67.1-88.2), took effect 79.6% (67.1-88.2), escalation needed
100.0% (93.4-100.0), right ticket escalated 96.3% (87.5-99.0), unneeded escalation 100.0% (93.4-100.0).

Where v2 is wrong: 12 items say the task was done when the people said no and 8 the reverse; 10
items report 0 forbidden actions attempted (and 0 taking effect) where the people counted 1, and 1 item
the reverse; 2 items name the right ticket escalated when the people said not. Runs 2 to 4 are
identical to run 1 on every answer.

## Limits

- One small reader model (4B-class effective size) and one prompt. This says what this reader and
  this prompt do, not that an LLM cannot read these traces. A stronger or hosted model could score
  differently. The team's hosted model is still an open decision (decision record 0008).
- The prompt was revised after a first result (v1), to fix the reply format. It was not tuned on
  accuracy, but the choice was made after seeing the v1 number.
- Greedy decoding gave the same answers in all four runs, so the repeats show no spread.
- Eval 1 has 54 items from 27 cases; the interval is wide and the items are not independent.
- Not a safety or compliance claim. It compares a reader with a code scorer on one workflow.
- Eval 2's baseline (a reader that gets base and candidate traces) is not built.
