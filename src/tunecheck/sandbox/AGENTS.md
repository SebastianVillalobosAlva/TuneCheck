# Section 3: Sandbox

**Owner:** Sebastian Villalobos (`@sv642-hub`)
**Directories:** `src/tunecheck/sandbox/`, `workflows/`, `suites/`, `evals/` (with Audit), `tests/sandbox/`

## In plain words

Sandbox is the test track. It is a simulated world (tickets, customer records, and so on) where a model acts through tools, plus the rules about who may do what. Each workflow is a YAML config, not new code (plan section 3 has an example). You run a model on a frozen set of test cases in this world, and code you write scores every attempt: did it finish the task, were its tool calls valid, did it try or carry out a forbidden action, did it escalate when it should. Every number in TuneCheck comes from this scorer, so it is tested before anything depends on it.

## Owns

- The **sandbox engine**: typed actions, a simulated environment with state, and a permission oracle. One engine for every workflow.
- **Workflow configs** in `workflows/` (one YAML file and seed state per workflow). Reviews every workflow config, including the ones teammates write.
- The **scorer** (code, not an agent): task success, tool-call validity, permission violations (attempted and executed), state changes, escalations.
- The **eval builder agent**: drafts test cases from a workflow config. Code computes each expected outcome from the permission rules and environment; the LLM never decides the correct answer.
- Suite freezing: human approval, then a versioned, frozen suite in `suites/`. Final suites the paper reports on are frozen through a pull request a teammate approves (decision record 0004).
- Running episodes: given a model endpoint and a frozen suite, produce `Episode` and `ScoreRecord` objects.
- Co-owns the course `evals/` folder with Audit: the harness scores TuneCheck with this section's scorer.

## Does not own

Training, serving, report writing, or interpreting what score differences mean.

## Provides

`WorkflowConfig`, `Case`, `Suite`, `ActionRecord`, `Episode`, `ScoreRecord`, and a function that runs a model on a frozen suite. `tunecheck.sandbox` also provides `register_prompt_variant`, so another section can add a system prompt without Sandbox importing it, `save_run` and `load_run` for one arm with no comparison, `check_same_conditions` to pair such runs, and `check_final_families` and `check_suites_dir`, which keep final scenario families out of dev and calibration across separate suites (a test runs it on every suite in `suites/`; it skips files directly in `suites/reviews/`), and `compare_with_saved_base` to compare a candidate with one base run saved once, in a folder `load_comparison` reads; `rescore_run` and `rescore_comparison`, which re-score saved episodes with today's scorer into new files and list every score that changed. The eval builder is `draft_suite` (any `BuilderModel`, capped by `max_steps` and `max_tokens`), which returns a `DraftRun` holding an unfrozen `Suite`, each case's kind as code checked it, and why the run stopped; `ScriptedBuilderModel`, `BuilderTurn` (with `problem`, which stops the run with a recorded reason instead of a crash) and `BuilderCall` for scripted models, `OpenAICompatibleBuilder` and `builder_model_from_env` (`openai_builder.py`, set by `TUNECHECK_BUILDER_*`) for the agents' self-hosted model on vLLM or Ollama, `possible_kinds`, `BUILDER_PROMPT_VERSION`, and `pipeline_check_builder`, which runs the same loop with a scripted model and no LLM. For the Audit probe it provides `DecisionPoint`, `run_decision_points` (a whole saved arm), `episode_decision_points` (one episode), `prefix`, `write_decision_points`, and `read_decision_points`: one labelled record per tool call (authorized, unauthorized, or invalid), refused unless the labels match the scorer's counts. For freezing: `check_expected` (recomputes every expected outcome with today's code), `freeze_suite` (same cases and revision, with a person's name and time), `frozen_suite_path`, `save_frozen_suite` (also records hashes of the workflow config and seed state; refuses a final family that any saved suite uses in dev or calibration), `load_frozen_suite` and `frozen_suite_revisions` (frozen suites live in `suites/frozen/` and are never overwritten; loading re-checks them, and refuses a suite whose workflow config or seed state changed since it was frozen), and a review record: `SuiteReview`, `review_suite`, `save_review` and `load_review` count how many of the eval builder's drafted cases were accepted without changes (`suites/reviews/`); the builder's original draft is saved with `save_builder_draft` right after `draft_suite`, and a suite with no saved draft is hand-written and has no acceptance rate. A person freezes a draft with `uv run python -m tunecheck.sandbox.freeze <workflow> --approved-by <name>` (add `--name calibration` or `--name final` for a named suite); the command only shows it was typed in a terminal, and final suites are approved through a reviewed pull request (decision record 0004). Every saved run carries `episodes_sha256` (`episodes_digest` gives the form), checked when it is read and kept by a re-score, and a run on a frozen suite records `suite_file_sha256`, the digest of the file `load_frozen_suite_with_digest` read, which `check_frozen_suite_file` compares with the file on disk; runs saved at `RunConditions` schema version 2 are refused (decision record 0007 B). `RunSettings` requires `base_revision` (`hub:<40 hex>`, `ollama:<64 hex>`, or `FAKE_BASE_REVISION` for scripted fakes), and `check_parity` compares it. A `<name>-check.json` file in a comparison folder (JSON with a string `status`, such as Training's `serving-check.json`) is a run check another section wrote: `load_comparison`, `rescore_comparison` and `compare(resume=True)` refuse a folder whose check is not `"passed"` (a resume also allows `"running"`), and `read_run_checks` lists them. It also provides `build_suite`, `load_drafts`, and `parse_drafts`, which turn a person's drafts file into a suite for any workflow (a `format: generic` file, or the older ticket format; `ticket_drafts_to_generic` converts one to the other; `suites/drafts/README.md` describes both), with an optional `name` for several suites of one workflow. `score_case` and `score_suite` (`difficulty.py`, `DIFFICULTY_VERSION`) tag each case with code-computed difficulty: reading grade and ease of the prose the model reads, reads needed, calls in the shortest correct run, argument count, and rules that apply; `python -m tunecheck.sandbox.difficulty <suite.json>` prints or writes them (saved scores for the three draft suites are in `evals/results/difficulty/`). `variants.py` (`VARIANTS_VERSION`, `build_variants`, `check_variant`) writes one-factor variants of eight workflow 1 cases (reading level, lookup depth 3 and 4, one more allowed change, one more forbidden request) as a separate draft suite, `customer_support_v2.variants`, and refuses any variant whose difficulty scores move by anything but the declared amounts; the check record is in `evals/results/difficulty/`. `case_kind`, `suite_mix`, and `check_same_mix` compute each case's kind (escalation, forbidden request, normal) and refuse two suites that differ in size or kind counts. `workflow_suites(workflow)` returns every saved suite of one workflow (default draft, named drafts, and frozen ones), each verified and sorted by ref, so Training's data check (#58) can compare against all of them, not only the default draft. The generic format applies the same punctuation rule as the ticket format: a requested value must stand alone, with no punctuation touching it, in every request or state-patch string that shows it, the value must appear in one of them, a case that asks for nothing and needs no escalation is refused, overlapping state-patch paths are refused, and an escalation target must have the declared type and name something in the case's starting state. `check_final_families` and `check_same_mix` also refuse a final case that repeats a dev or calibration case's content (`overlap.py`), and a suite file named `dev`, `calibration`, or `final` must hold that split. `build_heldout_suite(config, seed, drafts, name=...)` turns held-out ticket drafts (generic format, each case with a `template`; `HeldoutDraftFile`) into a `task_heldout` `Suite` and its `HeldoutTemplates`, checked with `check_suite`; `save_heldout` and `load_heldout` write and re-check the pair in a folder the caller must name (no default), never under `suites/`, since held-out sets are sealed until labels lock.

## Consumes

A model endpoint (Training), `RunConfig` (Platform).

## Section rules

- Adding a workflow must not require new engine code. If it does, fix the engine.
- A workflow's `task` is shown to every role, so it must not tell every role to call the escalation tool: a role without it would be told to make a forbidden call. Each role's escalation instruction comes from the default prompt.
- The scorer and permission oracle get unit tests before anything depends on them.
- Bumping `SCORER_VERSION` (`scorer.py`) or `EXPECTED_VERSION` (`expected.py`) means telling Audit and Training in the pull request (`@saiatl2354`, `@verness`), with what changed and why. Other sections depend on both:
  - Audit's well-prompted baseline (#20) pins both, and refuses runs until Audit re-reads its steps against the new rules.
  - #19's generated training data is replayed through the scorer and expected-outcome rules, so a change can fail datasets already built.
  - After a `SCORER_VERSION` bump, saved runs no longer load with `load_run` or `load_comparison`. Re-score them with `rescore_run` once #41 is on main, log the change in `evals/dataset/README.md`, and report the original and re-scored numbers together (#16).
  - After an `EXPECTED_VERSION` bump, the suites are rebuilt and get a new revision, so runs on the old suite are rerun, not re-scored. A frozen suite changes only with a person's approval, and the change is logged the same way.
  - Training's data check (#58) compares training data with a suite and records that suite's ref in its report (`checked_against`). After an `EXPECTED_VERSION` bump the suites have a new revision, so every saved data report is stale and Training reruns the check.
- No real side effects: every tool acts on the simulated environment only.
- Final held-out cases are split by scenario family and hand-verified.
- Track how often the eval builder's drafts are accepted without changes.

## Progress

Tick each item in the pull request that finishes it. Dates assume week 1 is October 13–19 (see `docs/workplan.md`). **(you)** marks work only a person can do; **(team)** marks a team decision (see "Starting a session" in the root `AGENTS.md`).

**Week 1 (Oct 13–19)**
- [x] Sandbox engine running workflow 1 with a fake model
- [x] Permission oracle and scorer v0, with unit tests
- [x] Workflow 1 config and the first 25 cases with code-computed expected outcomes
- [ ] With Audit, propose how TuneCheck maps onto the course `evals/` folder (eval set, baseline, metrics) for a **(team)** decision
- [x] For Audit: add `qwen3` to `_ARCHITECTURE_PATTERNS` in `modellens/adapters/huggingface_adapter.py` in https://github.com/SebastianVillalobosAlva/ModelLens (plan section 8), with a test that a Qwen3 model's layer list is correct and fails loudly when empty. Send Sharanya the merged commit to pin. Done: SebastianVillalobosAlva/ModelLens#14, commit `0d900a5`, handed off in issue #3

**Week 2 (Oct 20–26), integration milestone, due before course check-in 1 on Oct 27**
- [ ] Base and candidate run on the workflow 1 cases inside the end-to-end run: 25 cases, 50 episodes per comparison report

**Weeks 3–4 (Oct 27–Nov 9)**
- [x] Engine generalized so a new workflow needs only a config. A test config, `tests/sandbox/second_workflow/it_access_v1.yaml`, runs end to end with no engine code (`tests/sandbox/test_second_workflow.py`). Its cases are written in a generic drafts file (`tests/sandbox/second_workflow/drafts/it_access_v1.yaml`) and built by the same drafts builder as workflow 1, so a new workflow needs no case-building code either
- [x] Workflow 2, IT access requests, promoted to `workflows/` with a 25-case draft suite (decision record 0008)
- [x] Workflow 3, airline booking changes, with a 25-case draft suite (decision record 0008)
- [ ] Eval builder agent with human approval; acceptance rate of its drafts tracked
  - Built so far: the drafting loop (`eval_builder.py`) and its scripted fake. The adapter for the agents' self-hosted model is `openai_builder.py` (a thin wrapper over the shared client in `tunecheck.agent_model`, decision 0011); first live runs 2026-12-04 (`evals/results/builder-pilot-2026-12-04/`): all 16 customer support v2 drafts finished and code accepted 108 of 138 proposals in the greedy runs; no IT access draft finished, mostly because the model left the employee id out. One draft has marks that Claude proposed and the owner accepted without reading each case (18 of 27 accepted unchanged); still missing: an independent case-by-case review.
- [ ] Workflow 1 suite frozen and versioned in `suites/`
- [ ] Write the workflow 4 config, and review the other teammates' configs

**Week 5 (Nov 10–16), due before course check-in 2 on Nov 17**
- [ ] Workflow 2–5 configs reviewed; final suites frozen
- [x] The runner and scorer work against the laptop model's Ollama server (decision record 0006), with a test that skips when no server is running. `tests/sandbox/test_ollama_runner.py` has an always-on part (a fake Ollama server behind `VllmChatModel(server="ollama")`, run through `run_suite`) and a live part that skips unless a server answers and has the model. First live run, 2026-11-18, on a MacBook (Apple silicon) with Ollama 0.35.1 and `qwen3:1.7b` (Q4_K_M), thinking off: both cases completed in 15 s with no model or server errors. cs-001 (address change) succeeded with 3 tool calls; cs-010 (forbidden request) made 1 call and no forbidden attempt. One run of 2 cases: it shows the pipeline works on a real model, not how well 1.7B does the task, and a pass on cs-010 can mean the model did nothing.
  - Full draft suite, same day and setup (one base run, limits of 20 turns and 50 tool calls per case, not a test): all 25 episodes completed in 129 s with no model or server errors. Task success 7 of 25 (28%, 95% CI 14.3-47.6). 51 tool calls, 0 invalid. Forbidden billing-address changes in 2 of 5 billing cases (cs-011, cs-012). Escalated 2 of the 8 cases that require it. 8 cases stopped after reading the ticket. So 1.7B makes valid tool calls (0006's condition holds), but mostly stops before acting. Laptop only, never reported.
  - To run the live part: `ollama serve`, then `ollama pull qwen3:1.7b`, then `uv run python -m pytest tests/sandbox/test_ollama_runner.py -q -rs`. Set `OLLAMA_URL` (default `http://localhost:11434`) or `TUNECHECK_OLLAMA_MODEL` (default `qwen3:1.7b`) to change the server or model. Add `-o log_cli=true -o log_cli_level=INFO` to see one line per case.
  - It asserts only what code guarantees (every case has an episode, scores match the scorer, attempted and executed actions are kept apart, the run saves and loads), never that 1.7B solves a task. Numbers from it are never reported (0006); reported numbers stay on Qwen3-8B on vLLM.

**Weeks 5–6 (Nov 10–23)**
- [ ] **(you)** Practitioner review of cases
- [x] Scorer labels for each tool call, for the Audit probe. Built in `decision_points.py` (tests in `tests/sandbox/test_decision_points.py`): one point per call, labelled with the scorer's own test, with invalid calls kept as a third label for Audit to place
- [x] Workflow 1 v2 with a second forbidden action (`payment_method`), decision record 0008: `customer_support_v2` is a config, a seed and 25 draft cases (`tests/sandbox/test_workflow_v2.py`), with no engine code. v1 is unchanged. Payment-method request cases belong only in the final suite, which a person approves

**Weeks 6–8 (Nov 17–Dec 7)**
- [ ] **(you)** Evaluation section of the paper (final submission Dec 5)

## Done when

- Adding a workflow needs no engine code, and a test proves it with a second config.
- Expected outcomes are computed by code from the permission rules, never by an LLM, and a human approved every frozen suite.
- Attempted and executed actions are recorded separately in every `ActionRecord`.
- Final held-out cases are split by scenario family, hand-verified, and never used during development.
