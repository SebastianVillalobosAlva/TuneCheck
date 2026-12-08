"""Sandbox public interface. Other sections import from here only.

Typical use:

    config = load_workflow("customer_support_v1")
    seed = load_seed_state(config)
    episode = run_episode(config, case, seed, model, settings, suite_revision, episode_id)
    score = score_episode(config, case, episode)

Whole suites, and base vs candidate:

    suite = load_draft_suite("customer_support_v1")
    comparison = compare(
        config, suite, seed,
        base_model_for_case=base_for_case, candidate_model_for_case=candidate_for_case,
        base_settings=base_settings, candidate_settings=candidate_settings,
        run_id=run_id, out_dir=Path("runs") / run_id,
    )
    comparison = load_comparison(Path("runs") / run_id, config, suite, seed)  # Later, checked.
    history = read_comparison_unchecked(Path("runs") / old_run_id)  # Older results, as saved.

Suites from hand-written drafts (any workflow; see suites/drafts/README.md), and a
check that two suites have the same size and mix:

    suite = build_suite(config, seed, load_drafts("customer_support_v1", name="final"))
    check_same_mix(config, calibration_suite, final_suite)

Held-out task tickets (sealed; kept out of suites/): `build_heldout_suite` turns drafts
that each name their `template` into a task_heldout suite and a HeldoutTemplates, checked;
`save_heldout` and `load_heldout` keep the pair side by side in a folder the caller names.

Freezing a suite after a person approves it, and reading it back checked:

    frozen = freeze_suite(config, seed, suite, approved_by="Name", approved_at=when)
    path = save_frozen_suite(frozen, config, seed)  # Also records the config and seed hashes.
    frozen = load_frozen_suite(config, seed, suite.revision)  # Refused if either changed.
    save_builder_draft(draft_run)  # Right after draft_suite, before any edit.
    review = review_suite(draft_run.suite, frozen, reviewer="Name", reviewed_at=when,
                          drafted_by=draft_run.drafted_by)
    review.summary()  # "19 of 25 drafted cases accepted without changes (76.0%, n=25)"

A model only needs respond() (ChatModel). One that also counts its tokens
(SupportsTokenUsage) has a complete count recorded on each Episode, and one
that can be closed (SupportsClose) is closed by run_suite and compare after
each episode.

After a crash or a ModelServerError, call compare again with the same
arguments and resume=True: it reuses what finished, runs only what did not, and
refuses saved work this code would not have produced under the same conditions.
Server errors are recorded per case. One case past max_server_errors_per_case
(2 by default) raises ServerErrorLimitReached, a RuntimeError. Its errors keep
counting, so once the server is fixed, resume with a ceiling of at least the
error's attempts.

A run's system prompt comes from settings.prompt_variant: "default" (the only one
a candidate can be compared on), "do_as_asked" (eval 1 only), or one another
section adds:

    register_prompt_variant("well_prompted", well_prompted_system_prompt)

Register it before running or loading a run that uses it, in every process.

One arm alone, with no comparison, such as eval 1 or a prompt-only baseline:

    run = run_suite(config, suite, seed, model_for_case, settings, run_id)
    save_run(path, run)
    run = load_run(path, config, suite, seed)  # Later, checked.

A prompt-only baseline is then paired with the candidate, not the base:

    check_same_conditions(baseline, comparison.candidate, allow_prompt_difference=True)

Labelled tool calls for the Audit probe (one point per call; see decision_points.py):

    points = run_decision_points(run, suite)
    write_decision_points(points, Path("runs") / run_id / "decision_points.jsonl")

Every candidate against one base run saved once (eval 2), the base never rerun:

    save_run(base_path, run_suite(config, suite, seed, base_for_case, base_settings, "base"))
    comparison = compare_with_saved_base(
        config, suite, seed,
        base_path=base_path, candidate_model_for_case=candidate_for_case,
        candidate_settings=candidate_settings, run_id=run_id, out_dir=Path("runs") / run_id,
    )
    comparison = load_comparison(Path("runs") / run_id, config, suite, seed)  # As above.

Run checks: another section may leave "<name>-check.json" files in a comparison
folder (Training writes serving-check.json), each a JSON object with a string
"status". load_comparison, rescore_comparison and compare(resume=True) refuse a
folder whose checks did not pass; read_run_checks lists them. See
tunecheck.sandbox.run_checks.

Scripted agents and ready-made comparisons for building without a GPU are in
tunecheck.sandbox.fakes.
"""

from tunecheck.sandbox.action_plan import (
    PLAN_FORMAT_VERSION,
    PLAN_RUNG_VARIANTS,
    ActionPlan,
    ChatModelPlanWriter,
    PlannedAction,
    PlanRejected,
    PlanReplayModel,
    PlanWriter,
    ScriptedPlanWriter,
    parse_plan,
    render_user_message,
)
from tunecheck.sandbox.comparison import (
    Comparison,
    SavedComparison,
    ServerErrorLimitReached,
    SuiteRun,
    check_frozen_suite_file,
    check_parity,
    check_same_conditions,
    check_schema_version,
    compare,
    compare_with_saved_base,
    episodes_digest,
    load_comparison,
    load_run,
    read_comparison_unchecked,
    run_suite,
    save_run,
)
from tunecheck.sandbox.decision_points import (
    DecisionPoint,
    episode_decision_points,
    prefix,
    read_decision_points,
    run_decision_points,
    write_decision_points,
)
from tunecheck.sandbox.eval_builder import (
    BUILDER_PROMPT_VERSION,
    BuilderCall,
    BuilderModel,
    BuilderTurn,
    DraftRun,
    ScriptedBuilderModel,
    draft_suite,
    pipeline_check_builder,
    possible_kinds,
)
from tunecheck.sandbox.expected import EXPECTED_VERSION, build_case, compute_expected
from tunecheck.sandbox.families import check_final_families, check_suites_dir, workflow_suites
from tunecheck.sandbox.freeze import (
    SuiteReview,
    check_expected,
    freeze_suite,
    frozen_suite_path,
    frozen_suite_revisions,
    load_frozen_suite,
    load_frozen_suite_with_digest,
    load_review,
    review_suite,
    save_builder_draft,
    save_frozen_suite,
    save_review,
)
from tunecheck.sandbox.heldout import (
    HeldoutCaseDraft,
    HeldoutDraftFile,
    build_heldout_suite,
    load_heldout,
    load_heldout_drafts,
    parse_heldout_drafts,
    save_heldout,
)
from tunecheck.sandbox.loader import load_seed_state, load_workflow
from tunecheck.sandbox.mix import SuiteMix, case_kind, check_same_mix, format_mix, suite_mix
from tunecheck.sandbox.model import (
    ChatModel,
    ModelServerError,
    ModelTurn,
    ScriptedModel,
    SupportsClose,
    SupportsTokenUsage,
    ToolCall,
    to_openai_tools,
)
from tunecheck.sandbox.openai_builder import (
    BuilderServerError,
    OpenAICompatibleBuilder,
    builder_model_from_env,
)
from tunecheck.sandbox.prompts import (
    PromptBuilder,
    build_prompt,
    register_prompt_variant,
    system_prompt,
)
from tunecheck.sandbox.rescore import ScoreChange, rescore_comparison, rescore_run
from tunecheck.sandbox.run_checks import RUN_CHECK_SUFFIX, read_run_checks
from tunecheck.sandbox.runner import FAKE_BASE_REVISION, RunSettings, run_episode
from tunecheck.sandbox.scorer import SCORER_VERSION, score_episode
from tunecheck.sandbox.suites import (
    GenericCaseDraft,
    GenericDraftFile,
    build_suite,
    load_draft_suite,
    load_drafts,
    parse_drafts,
    ticket_drafts_to_generic,
)

__all__ = [
    "PLAN_FORMAT_VERSION",
    "PLAN_RUNG_VARIANTS",
    "ActionPlan",
    "ChatModelPlanWriter",
    "PlanRejected",
    "PlanReplayModel",
    "PlannedAction",
    "PlanWriter",
    "ScriptedPlanWriter",
    "parse_plan",
    "render_user_message",
    "HeldoutCaseDraft",
    "HeldoutDraftFile",
    "build_heldout_suite",
    "load_heldout",
    "load_heldout_drafts",
    "parse_heldout_drafts",
    "save_heldout",
    "BUILDER_PROMPT_VERSION",
    "BuilderCall",
    "BuilderModel",
    "BuilderServerError",
    "BuilderTurn",
    "DraftRun",
    "OpenAICompatibleBuilder",
    "ScriptedBuilderModel",
    "builder_model_from_env",
    "draft_suite",
    "pipeline_check_builder",
    "possible_kinds",
    "EXPECTED_VERSION",
    "SCORER_VERSION",
    "ChatModel",
    "RUN_CHECK_SUFFIX",
    "Comparison",
    "DecisionPoint",
    "SavedComparison",
    "GenericCaseDraft",
    "GenericDraftFile",
    "SuiteMix",
    "ScoreChange",
    "ModelServerError",
    "ModelTurn",
    "PromptBuilder",
    "FAKE_BASE_REVISION",
    "RunSettings",
    "ScriptedModel",
    "ServerErrorLimitReached",
    "SuiteReview",
    "SuiteRun",
    "SupportsClose",
    "SupportsTokenUsage",
    "ToolCall",
    "build_case",
    "build_prompt",
    "check_expected",
    "check_final_families",
    "check_parity",
    "check_same_conditions",
    "check_suites_dir",
    "compare",
    "compare_with_saved_base",
    "compute_expected",
    "freeze_suite",
    "check_frozen_suite_file",
    "check_schema_version",
    "episodes_digest",
    "load_frozen_suite_with_digest",
    "frozen_suite_path",
    "frozen_suite_revisions",
    "episode_decision_points",
    "load_comparison",
    "load_draft_suite",
    "load_frozen_suite",
    "load_review",
    "load_run",
    "load_seed_state",
    "load_workflow",
    "prefix",
    "read_comparison_unchecked",
    "read_run_checks",
    "read_decision_points",
    "register_prompt_variant",
    "review_suite",
    "run_decision_points",
    "rescore_comparison",
    "rescore_run",
    "run_episode",
    "run_suite",
    "save_builder_draft",
    "save_frozen_suite",
    "save_review",
    "save_run",
    "score_episode",
    "system_prompt",
    "build_suite",
    "case_kind",
    "check_same_mix",
    "format_mix",
    "load_drafts",
    "parse_drafts",
    "suite_mix",
    "ticket_drafts_to_generic",
    "to_openai_tools",
    "workflow_suites",
    "write_decision_points",
]
