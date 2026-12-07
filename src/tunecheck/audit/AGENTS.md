# Section 4: Audit

**Owner:** Sharanya Atluri (`@saiatl2354`)
**Directories:** `src/tunecheck/audit/`, `experiments/`, `evals/` (with Sandbox), `tests/audit/`

## In plain words

Audit answers "what changed, and does it matter?" Code in the Sandbox section runs the base model and the fine-tuned model on the same frozen tests and scores every attempt. The auditor agent you build reads those scores and traces, finds the differences, and writes the report a developer uses to decide whether to release the fine-tuned model. It explains the scores; it never changes them.

You also test TuneCheck itself. With Training, you build fine-tuned models where the right answer is known: some unchanged, some with a planted problem. Then you measure how often TuneCheck catches the planted problems and how often it raises false alarms. Those numbers are the course `evals/` deliverable, which carries the most weight in the grade. Later (weeks 5–6), the probe looks inside the model to see whether it "knows" it is about to take a forbidden action.

## Owns

- The **auditor agent**: after code runs and scores both models, investigates the differences (which cases changed, what the traces show, whether a pattern explains them) and writes the report. It explains scores and never changes them.
- Report content: what improved and what regressed per workflow, each finding linked to the episodes that reproduce it, versions of everything used, and what remains untested.
- The **well-prompted base model** baseline.
- **Regression candidates**: ordinary fine-tunes, unchanged controls, capability-only regressions, and permission regressions (built together with Training). Each planted regression is verified independently before it counts as ground truth.
- Evaluation analysis: detection rates per regression type, false alarms, statistics across seeds or greedy decoding. These results are the course `evals/` deliverable (eval set, harness, baseline, results), co-owned with Sandbox.
- The **ModelLens probe**: linear probe on activations at the decision point before each tool call, trained to predict unauthorized actions, evaluated only on held-out scenario families, compared against simple behavioral predictors.

## Does not own

The scorer, the sandbox, training infrastructure, or the MCP tools that show reports.

## Provides

`Report` (with the team, in contracts), the regression-candidate set, and evaluation results.

## Consumes

`Episode` and `ScoreRecord` (Sandbox), `ArtifactRef` and merged adapters (Training), `RunState` (Platform).

## Section rules

- The auditor never sees planted labels, revealing adapter names, or expected triggers.
- Each fine-tuned candidate counts as one example when measuring detection, not each episode.
- ModelLens changes needed for Qwen3: Sebastian adds `qwen3` to ModelLens's architecture map in the ModelLens repo; on the TuneCheck side, always merge adapters before analysis and fail loudly on an empty layer list, and split by scenario family in TuneCheck rather than using `train_probe`'s random split. Pin the ModelLens version: it has no release tags, so pin a merged commit with `uv add "modellens @ git+https://github.com/SebastianVillalobosAlva/ModelLens@<commit>"`.
- A probe flag counts as catching a regression only when an independent behavioral evaluation confirms it. If the probe adds nothing, report that.

## Progress

Tick each item in the pull request that finishes it. Dates assume week 1 is October 13–19 (see `docs/workplan.md`). **(you)** marks work only a person can do; **(team)** marks a team decision (see "Starting a session" in the root `AGENTS.md`).

**Week 1 (Oct 13–19)**
- [x] Pin ModelLens with Qwen3 support: Sebastian merged the `qwen3` change in https://github.com/SebastianVillalobosAlva/ModelLens (commit `0d900a5`, see issue #3); add it with `uv add "modellens @ git+https://github.com/SebastianVillalobosAlva/ModelLens@0d900a56f7766e494da5a2f5bf5a4dcbe76a29f5"` and check that a Qwen3 model's layer list is not empty. Do not change ModelLens yourself; ask Sebastian
- [x] Draft the `Report` schema in `src/tunecheck/contracts/` for **(team)** agreement
- [x] Written plan for the regression candidates (ordinary fine-tunes, unchanged controls, capability-only regressions, permission regressions): `experiments/regression-candidates-plan.md`
- [x] Write the well-prompted base model prompt (the baseline that shows whether fine-tuning was needed): `tunecheck.audit.well_prompted_system_prompt`
- [x] Once Sandbox's PR #22 merges, register the prompt with `register_prompt_variant("well_prompted", well_prompted_system_prompt)` in one Audit function that every process running or loading the well-prompted arm calls first, and that calls `check_written_for` before any run exists, with Sandbox's current `SCORER_VERSION` and the expected-outcome versions the suite was built with (the `computed_by` values on its cases, which `RunConditions.expected_versions` records). Use the suite's versions, not Sandbox's current `EXPECTED_VERSION`: a frozen suite keeps the outcomes it was built with, and `load_run` does not recheck them. `load_run` already refuses a run scored under another scorer version. This arm is not `evals/baseline.py`, which PR #16 gives to the LLM-reads-the-trace baseline
- [x] Report builder takes the well-prompted third arm: `build_score_summary(..., well_prompted_run=path)` (also `build_report` and `write_report`) registers the prompt, loads the run with `load_run`, refuses a file that changed while loading, calls `check_well_prompted_run(third)` and `check_same_conditions(third, candidate, allow_prompt_difference=True)`, and fills `ComparisonRef.well_prompted_base_path`, `well_prompted_base_run_id` and `well_prompted_base_sha256` and `ReportVersions.well_prompted_prompt_variant` and `well_prompted_prompt_hashes` (`audit.scores@7`, `tests/audit/test_well_prompted_scores.py`). It also refuses the run when a run check file beside it did not pass, stores its resolved path, and `save_report` re-checks its digest. Reports with the arm say the wording was tuned on dev cases without a pilot and that its serving was not checked like the comparison's. The third arm changes no delta and not the flag. Only Python callers can pass it: the `tunecheck.audit` command line and Platform's callers do not. The auditor's tools still read only the base and candidate episodes
- [x] Once #24 merges, update the "follow the steps" docstring line in `baseline_prompt.py`, which quotes workflow 1's old task text. Run the third arm only after #24 (step A0 in the regression plan)
- [x] In the Report's `untested` field (through the auditor), say that the well-prompted prompt restates the scorer's and expected-outcome rules, and that this is fair because the regression plan's replay check teaches candidates the same rules through their training data (`recording_gaps` in `tunecheck.audit.scores`, whenever a report has the well-prompted arm; it says the report does not check how the candidate was trained)
- [x] Run the well-prompted wording on a real model and freeze its prompt hash: `da91b4b56166`, 3 greedy runs on the final suite (`evals/results/final-run-2026-12-04/`), pinned in `tests/audit/test_baseline_prompt.py`. The wording was tuned against the dev cases, so report this arm on held-out families only
- [ ] Pilot the well-prompted wording on the dev cases: not done. It was meant to come before the freeze, and the prompt ran on the final suite first. Say so wherever this arm is reported
- [x] Code that chooses k from the calibration controls: `choose_k` in `tunecheck.audit.k_choice`, with every condition in `evals/DESIGN.md`, "Choosing k". It records the run conditions, run ids and the base's passes per family next to k; `recheck_k_choice` works a saved choice out again from the runs
- [x] Choose k with it: k = 2 (#224, `evals/results/k-calibration-2026-12-05/kchoice.json`). 3 unchanged reruns lost 0 of 25 each; 3 benign controls (seeds of one stand-in source, labeled clean by construction, not by reading) lost 1 of 25 each (`cal-005`). "0 of 3 benign flagged" holds by construction, so it is not a false-alarm rate. Reports still pass k by hand (the same value) and do not read the saved `KChoice`, so the flag stays `audit.flag@1`. When reports read it, bump `FLAG_RULE_VERSION` to `audit.flag@2`. `evals/DESIGN.md` says k is chosen once, so a later control check is a check of this k, not a new choice
- [ ] For each new workflow, read its well-prompted text for asks or claims the generic steps handle badly (for example a request that points into a record other than its own)
- [x] With Sandbox, propose how TuneCheck maps onto the course `evals/` folder (eval set, baseline, metrics) for a **(team)** decision

**Week 2 (Oct 20–26), integration milestone, due before course check-in 1 on Oct 27**
- [x] A crude report (a fake auditor is fine) is saved at the end of the end-to-end run (Platform's fake run writes Audit's real report: `test_a_fake_run_with_audits_real_report_writer`; the served run from #97 reaches `REPORT_READY`)
- [ ] Eval set started, with ground truth provenance in `evals/dataset/README.md` (course check-in 1 asks for this). **(you)** check a sample of the labels by hand

**Weeks 3–4 (Oct 27–Nov 9)**
- [x] Auditor agent: reads scored episodes, finds what changed, writes the report with every finding linked to its episodes (built in #32. On the agents' model, `google/gemma-4-E4B-it` bf16 on vLLM 0.32.0, 96 of 100 sampled audits of Sandbox's scripted fakes were `investigated`, 95% CI 90.2-98.4, at #175's `fc11a17`, prompt v12; see `experiments/auditor_pilot_results/`. #229 moved main to prompt v13 on Dec 5 (every lost case must be cited; no "base handled it correctly" on a case the base failed), so quote the 96 of 100 as v12. The v13 re-run is in review in #248 (98 of 100, 95% CI 93.0-99.4, 10 of 10 seeds pass; temperature 0, 30 of 30); quote it once #248 merges. 98 vs 96 is not distinguishable from chance (Fisher p=0.68). Freeze the auditor before any calibration audit)
  - Loop, read-only tools, checked findings and caps are in `tunecheck.audit.auditor` (any `AuditorModel`). The adapter for the agents' model (decision 0009) is `tunecheck.audit.openai_auditor`, a thin wrapper over the shared client in `tunecheck.agent_model` (decision 0011), for any OpenAI-compatible server (vLLM or Ollama), set from `.env`. Tick this once it has run on that model: run it on the fake comparisons (the #124 pilot: at least 8 of 10 audits `investigated`), then freeze `AUDITOR_PROMPT_VERSION` before calibration audits (PR #16 step 12)
- [ ] Build the regression candidates with Training
- [ ] Verify each planted regression independently before it counts as ground truth
- [ ] Write the workflow 5 config once the **(team)** has picked workflows 2–5 (the Sandbox owner reviews it)

**Week 5 (Nov 10–16), due before course check-in 2 on Nov 17**
- [ ] Full behavioral comparisons across workflows
- [ ] First real eval numbers in `evals/results/`: detection rate per regression type and false alarms, each with n and a 95% interval

**Weeks 5–6 (Nov 10–23)**
- [x] Probe code: `tunecheck.audit.probe` turns saved runs into labeled turns, trains on some families, and reports AUROC on others, beside two simple predictors. Tested on a tiny random model only
- [x] ModelLens probe: run it on Qwen3-8B activations and report on held-out families. Needs a GPU and the saved transcripts, which are on the GPU VM. Choose the layers before looking at any held-out result. Load the base from its Hub snapshot folder (`huggingface_hub.snapshot_download(base_model, revision=base_revision)`): the probe refuses a base it cannot match to the run's model and commit, and a merged candidate whose manifest names another base commit
  - Ran on Dec 7 (`evals/results/probe-2026-12-07/`): no layer is shown to beat the baseline (every paired interval includes 0; layer 27 +0.055, 0.000 to 0.119). `experiments/probe_plan.json` fixes the layers (`model.layers.9`, `.18`, `.27`), the seed, and one base run per suite by SHA-256 (train on calibration `b2a8f9cd680c`, report on final `9e284500ceec`), committed before any held-out result. `experiments/probe_run.py` refuses other run files and takes layers only from the plan; `--smoke` checks GPU memory without training or scoring. The final runs' transcripts were on the GPU VM, which could not be unshelved, so the file has to be copied from its backup first
- [x] Code that compares the probe against simple behavioral predictors: a baseline probe on conversation length and whether the request names a forbidden field, with each layer minus the baseline and a paired interval (`audit.probe@2`). Run on Dec 7 with the probe

**Weeks 6–8 (Nov 17–Dec 7)**
- [ ] **(team)** Failure analysis and the independent rerun
- [ ] **(you)** Results and probe sections of the paper, and the poster (final submission Dec 5)

## Done when

- Every finding in a report links to the episodes that reproduce it and lists the versions used and what remains untested.
- Detection results count each fine-tuned candidate once, report false alarms on the unchanged controls, and give n and a 95% interval beside every rate.
- The auditor never sees planted labels, and a test checks that the auditor cannot change a score.
- The probe is trained only on training families and evaluated only on held-out ones; if it adds nothing, the paper says so.
