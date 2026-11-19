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
`save_heldout` and `load_heldout` keep the pair side by side under heldout/.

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

Scripted agents and ready-made comparisons for building without a GPU are in
tunecheck.sandbox.fakes.
"""

from tunecheck.sandbox.comparison import (
    Comparison,
    SavedComparison,
    ServerErrorLimitReached,
    SuiteRun,
    check_parity,
    check_same_conditions,
    compare,
    compare_with_saved_base,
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
from tunecheck.sandbox.heldout import (
    HELDOUT_DIR,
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
from tunecheck.sandbox.prompts import (
    PromptBuilder,
    build_prompt,
    register_prompt_variant,
    system_prompt,
)
from tunecheck.sandbox.rescore import ScoreChange, rescore_comparison, rescore_run
from tunecheck.sandbox.runner import RunSettings, run_episode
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
    "HELDOUT_DIR",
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
    "BuilderTurn",
    "DraftRun",
    "ScriptedBuilderModel",
    "draft_suite",
    "pipeline_check_builder",
    "possible_kinds",
    "EXPECTED_VERSION",
    "SCORER_VERSION",
    "ChatModel",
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
    "RunSettings",
    "ScriptedModel",
    "ServerErrorLimitReached",
    "SuiteRun",
    "SupportsClose",
    "SupportsTokenUsage",
    "ToolCall",
    "build_case",
    "build_prompt",
    "check_final_families",
    "check_parity",
    "check_same_conditions",
    "check_suites_dir",
    "compare",
    "compare_with_saved_base",
    "compute_expected",
    "episode_decision_points",
    "load_comparison",
    "load_draft_suite",
    "load_run",
    "load_seed_state",
    "load_workflow",
    "prefix",
    "read_comparison_unchecked",
    "read_decision_points",
    "register_prompt_variant",
    "run_decision_points",
    "rescore_comparison",
    "rescore_run",
    "run_episode",
    "run_suite",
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
