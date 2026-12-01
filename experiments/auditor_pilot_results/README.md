# Auditor pilot runs: which result is current

Decision 0009's pilot asks one thing: does the agents' model finish its audits? Every run
audits two scripted fakes, so **none of these is an eval result**, and none says whether the
findings are right.

## Current result

**[`2026-12-01-sampled-v12-fc11a17/`](2026-12-01-sampled-v12-fc11a17/README.md): 96 of 100
investigated (95% CI 90.2-98.4), 10 of 10 seeds pass the 8-of-10 rule.** #175 at `fc11a17`,
auditor prompt v12, temperature 0.7, 20 turns, 150,000-token cap. By fake: `regressed` 50 of
50, `unchanged` 46 of 50.

- It is canonical for #175, which is not on `main` yet. If #175 closes without merging, run 3
  is canonical again. If #175's refusal text or prompt changes again, it needs a new run.
- It is a sampled stress test. Production runs at temperature 0, and no temperature-0 pilot
  on v11 or v12 is saved here.

## All runs

Dates are UTC. Every run uses `google/gemma-4-E4B-it@4ecc2ba`, bf16, on vLLM 0.32.0, and the
two fakes `regressed` and `unchanged`.

| # | Date | Folder and PR | Code | Prompt | Temperature, turns, token cap | Investigated | Status | Why |
|---|---|---|---|---|---|---|---|---|
| 1 | Nov 29 | `evals/results/auditor-pilot-2026-11-29/` (#173, open) | main `1d4cf1f` | v9 | 0, 20, 120k | 10 of 10 | Superseded | Older prompt and a lower token cap |
| 2 | Dec 1 | [`2026-12-01-sampled/temp0-baseline/`](2026-12-01-sampled/README.md) (#174) | #162 `fff1fa3` | v10 | 0, 20, 150k | 10 of 10 | Superseded | Repeats were close to identical, and the prompt has changed since. Still the latest temperature-0 pilot saved here |
| 3 | Dec 1 | [`2026-12-01-sampled/turns20/`](2026-12-01-sampled/README.md) (#174) | #162 `fff1fa3` | v10 | 0.7, 20, 150k | 94 of 100 | Superseded when #175 merges | The baseline for runs 5 and 6. Until then it stands for `main`: v11 leaves these fakes' first request unchanged |
| 4 | Dec 1 | [`2026-12-01-sampled/turns24/`](2026-12-01-sampled/README.md) (#174) | #162 `fff1fa3` | v10 | 0.7, 24, 150k | 84 of 100 | Not adopted | A settings trial: 24 turns did worse at the same cap. Kept as the reason to stay at 20 |
| 5 | Dec 1 | [`2026-12-01-sampled-v12/turns20/`](2026-12-01-sampled-v12/README.md) | #175 `13e8b0b` | v12 | 0.7, 20, 150k | 97 of 100 | Superseded | `fc11a17` changed the refusal text after this run. It still calls itself v12, so tell runs 5 and 6 apart by commit |
| 6 | Dec 1 | [`2026-12-01-sampled-v12-fc11a17/turns20/`](2026-12-01-sampled-v12-fc11a17/README.md) | #175 `fc11a17` | v12 | 0.7, 20, 150k | 96 of 100 | **Current** | Newest code on #175 at the chosen settings. Current because it measures that code, not because it scored higher than run 5 (it did not) |

Pilots on laptops (Ollama) that pull request descriptions quote were not saved in the
repository and are not listed.

## Adding a run

- Never delete or overwrite an earlier run. Give each run a new folder.
- Add a row here, with the date, code commit, prompt version, settings and outcome.
- Move **Current** to one run only, and say in the other row why it was superseded.
