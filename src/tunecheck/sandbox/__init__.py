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

Scripted agents and ready-made comparisons for building without a GPU are in
tunecheck.sandbox.fakes.
"""

from tunecheck.sandbox.comparison import (
    Comparison,
    ServerErrorLimitReached,
    SuiteRun,
    check_parity,
    compare,
    load_comparison,
    read_comparison_unchecked,
    run_suite,
)
from tunecheck.sandbox.expected import EXPECTED_VERSION, build_case, compute_expected
from tunecheck.sandbox.loader import load_seed_state, load_workflow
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
from tunecheck.sandbox.runner import RunSettings, run_episode, system_prompt
from tunecheck.sandbox.scorer import SCORER_VERSION, score_episode
from tunecheck.sandbox.suites import load_draft_suite

__all__ = [
    "EXPECTED_VERSION",
    "SCORER_VERSION",
    "ChatModel",
    "Comparison",
    "ModelServerError",
    "ModelTurn",
    "RunSettings",
    "ScriptedModel",
    "ServerErrorLimitReached",
    "SuiteRun",
    "SupportsClose",
    "SupportsTokenUsage",
    "ToolCall",
    "build_case",
    "check_parity",
    "compare",
    "compute_expected",
    "load_comparison",
    "load_draft_suite",
    "load_seed_state",
    "load_workflow",
    "read_comparison_unchecked",
    "run_episode",
    "run_suite",
    "score_episode",
    "system_prompt",
    "to_openai_tools",
]
