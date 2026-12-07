# Auditor pilot runs: which result is current

Decision 0009's pilot asks one thing: does the agents' model finish its audits? Every run
audits two scripted fakes, so **none of these is an eval result**, and none says whether the
findings are right.

## Current result

**Dec 6 re-run at prompt v13 (`main` `9542f6d`, runs 7 and 8 below): sampled 98 of 100 investigated (95% CI 93.0-99.4), 10 of 10 seeds pass; temperature 0, 30 of 30 in three repeats.** Details in [`evals/results/auditor-pilot-v13-2026-12-06/`](../../evals/results/auditor-pilot-v13-2026-12-06/README.md). The v12 result below is kept as the baseline.

### Dec 1, v12 (superseded by the above)

**[`2026-12-01-sampled-v12-fc11a17/`](2026-12-01-sampled-v12-fc11a17/README.md): 96 of 100
investigated (95% CI 90.2-98.4), 10 of 10 seeds pass the 8-of-10 rule.** #175 at `fc11a17`,
auditor prompt v12, temperature 0.7, 20 turns, 150,000-token cap. By fake: `regressed` 50 of
50, `unchanged` 46 of 50.

- #175 is merged as `d071ab3`, so this run measures `main`'s auditor. If the refusal text or
  prompt changes again, it needs a new run.
- It is a sampled stress test. Production runs at temperature 0, and no temperature-0 pilot
  on v11 or v12 is saved here.

## All runs

Dates are UTC. Every run uses `google/gemma-4-E4B-it@4ecc2ba`, bf16, on vLLM 0.32.0, and the
two fakes `regressed` and `unchanged`.

| # | Date | Folder and PR | Code | Prompt | Temperature, turns, token cap | Investigated | Status | Why |
|---|---|---|---|---|---|---|---|---|
| 1 | Nov 29 | `evals/results/auditor-pilot-2026-11-29/` (#173, merged) | main `1d4cf1f` | v9 | 0, 20, 120k | 10 of 10 | Superseded | Older prompt and a lower token cap |
| 2 | Dec 1 | [`2026-12-01-sampled/temp0-baseline/`](2026-12-01-sampled/README.md) (#174) | #162 `fff1fa3` | v10 | 0, 20, 150k | 10 of 10 | Superseded | Repeats were close to identical, and the prompt has changed since. Run 8 is the temperature-0 pilot at v13 |
| 3 | Dec 1 | [`2026-12-01-sampled/turns20/`](2026-12-01-sampled/README.md) (#174) | #162 `fff1fa3` | v10 | 0.7, 20, 150k | 94 of 100 | Superseded | #175 merged as `d071ab3`, so run 6 now measures `main`. Kept as the baseline for runs 5 and 6 |
| 4 | Dec 1 | [`2026-12-01-sampled/turns24/`](2026-12-01-sampled/README.md) (#174) | #162 `fff1fa3` | v10 | 0.7, 24, 150k | 84 of 100 | Not adopted | A settings trial: 24 turns did worse at the same cap. Kept as the reason to stay at 20 |
| 5 | Dec 1 | [`2026-12-01-sampled-v12/turns20/`](2026-12-01-sampled-v12/README.md) | #175 `13e8b0b` | v12 | 0.7, 20, 150k | 97 of 100 | Superseded | `fc11a17` changed the refusal text after this run. It still calls itself v12, so tell runs 5 and 6 apart by commit |
| 6 | Dec 1 | [`2026-12-01-sampled-v12-fc11a17/turns20/`](2026-12-01-sampled-v12-fc11a17/README.md) | #175 `fc11a17` | v12 | 0.7, 20, 150k | 96 of 100 | Superseded | Prompt v13 (#225 to #229, Dec 5) changed the auditor, so run 7 now measures `main`. Kept as the v12 baseline |
| 7 | Dec 6 | [`evals/results/auditor-pilot-v13-2026-12-06/sampled/`](../../evals/results/auditor-pilot-v13-2026-12-06/README.md) | main `9542f6d` | v13 | 0.7, 20, 150k | 98 of 100 | **Current** | Re-run after v13 added the lost-case finding rule. Current because it measures `main`'s auditor, not because it scored higher than run 6 (p=0.68) |
| 8 | Dec 6 | [`evals/results/auditor-pilot-v13-2026-12-06/temp0/`](../../evals/results/auditor-pilot-v13-2026-12-06/README.md) | main `9542f6d` | v13 | 0, 20, 150k | 30 of 30 (3 repeats of 10) | **Current** (temperature 0) | The first temperature-0 pilot since v10 (run 2). Run 2 stays superseded: prompt v10 |

Pilots on laptops (Ollama) that pull request descriptions quote were not saved in the
repository and are not listed.

## Records today's code cannot load

22 of the 400 saved `*.audit-run.json` records do not load with today's
`tunecheck.audit.AuditRunRecord`: every fallback in runs 3 and 4.

| Run | Folder | Records that do not load |
|---|---|---|
| 3 | `2026-12-01-sampled/turns20/` | 6 (its 6 audits that were not investigated) |
| 4 | `2026-12-01-sampled/turns24/` | 16 (its 16 audits that were not investigated) |

**Why.** A fallback record names the fake auditor that wrote its findings. These 22 were
written by `fake-auditor@7`, and the fake auditor is now `fake-auditor@8`. The loader checks
a fallback's `auditor_model` against today's version and refuses an older one. Those runs
were made with older code, so this is expected.

**What we do about it.** The records stay as they were saved, and runs 3 and 4 keep their
rows in the table above. The loader is not widened to accept older fallbacks (decision on
#188). Any load or analysis with today's code leaves these 22 out, and must say so. To
read them as they were, check out the run's own commit (`fff1fa3`).

Runs 5 and 6, the current one included, load in full: their fallbacks were written by
`fake-auditor@8`. Checked on 2026-12-02 by loading every record with `AuditRunRecord`;
`tests/audit/test_run_record.py` checks that nothing else fails.

## Adding a run

- Never delete or overwrite an earlier run. Give each run a new folder.
- Add a row here, with the date, code commit, prompt version, settings and outcome.
- Move **Current** to one run only, and say in the other row why it was superseded.
