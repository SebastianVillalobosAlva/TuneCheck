"""Model lifecycle: token usage recorded on the Episode, and every model run_suite builds closed.

A model only needs respond(). One that counts its tokens (SupportsTokenUsage)
has a complete count recorded; one that can be closed (SupportsClose) is closed
by run_suite after its episode, whatever the outcome. ScriptedModel is neither.
"""

import dataclasses
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, Episode, Message, Suite, ToolSpec, WorkflowConfig
from tunecheck.sandbox import (
    ChatModel,
    ModelServerError,
    ModelTurn,
    RunSettings,
    ScriptedModel,
    SupportsClose,
    SupportsTokenUsage,
    compare,
    load_comparison,
    load_draft_suite,
    run_episode,
    run_suite,
)
from tunecheck.sandbox.fakes import FAKE_BASE, fake_comparison, ideal_calls, scripted_agent
from tunecheck.sandbox.partial import read_partial

CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="adapter-1")
# Tokens a _Served model counts for each response, as a server's usage field would.
IN, OUT = 100, 10
CLOSE_FAILED = "closing the model failed"


class _Served:
    """A stand-in for a served model: it counts tokens per response and can be closed.

    Args:
        inner: The model whose turns it returns. Not needed when fail is set.
        fail: Raised by every respond, after counting that response's tokens,
            as a reply cut off at the token limit still reports its usage.
        usage_complete: False plays a server that left usage out of a response.
        close_error: Raised by close, after counting the close.
    """

    def __init__(
        self,
        inner: ChatModel | None = None,
        fail: Exception | None = None,
        usage_complete: bool = True,
        close_error: Exception | None = None,
    ) -> None:
        self._inner = inner
        self._fail = fail
        self._close_error = close_error
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_complete = usage_complete
        self.responses = 0
        self.closes = 0

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        if self.closes:
            raise RuntimeError("the model was used after it was closed")
        self.responses += 1
        self.input_tokens += IN
        self.output_tokens += OUT
        if self._fail is not None:
            raise self._fail
        return self._inner.respond(messages, tools)

    def close(self) -> None:
        self.closes += 1
        if self._close_error is not None:
            raise self._close_error


class _Reports:
    """A model that reports fixed usage values, well-formed or not."""

    def __init__(
        self,
        inner: ChatModel,
        input_tokens: Any = 1,
        output_tokens: Any = 1,
        usage_complete: Any = True,
    ) -> None:
        self._inner = inner
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.usage_complete = usage_complete

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        return self._inner.respond(messages, tools)


class _CountsWithoutFlag:
    """A model with token counts but no usage_complete, so nothing says they are whole."""

    def __init__(self, inner: ChatModel) -> None:
        self._inner = inner
        self.input_tokens = 5
        self.output_tokens = 5

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        return self._inner.respond(messages, tools)


@pytest.fixture
def suite() -> Suite:
    """The committed workflow 1 suite."""
    return load_draft_suite("customer_support_v1")


def _ideal(
    seed: dict[str, Any],
    case: Case,
) -> ScriptedModel:
    """The ideal agent for a case: read the ticket, act, reply. Three responses."""
    return scripted_agent(case, ideal_calls(seed, case))


def _served(
    seed: dict[str, Any],
    built: list[_Served],
    **options: Any,
) -> Callable[[Case], ChatModel]:
    """A factory of served ideal agents, keeping each model it builds in built."""

    def factory(case: Case) -> ChatModel:
        model = _Served(_ideal(seed, case), **options)
        built.append(model)
        return model

    return factory


def _episode(
    config: WorkflowConfig,
    case: Case,
    seed: dict[str, Any],
    settings: RunSettings,
    model: ChatModel,
) -> Episode:
    """Run one episode through the public run_episode."""
    return run_episode(config, case, seed, model, settings, "draft", "ep-test")


def _tokens(episodes: list[Episode]) -> list[tuple[int | None, int | None]]:
    """Each episode's (input_tokens, output_tokens)."""
    return [(episode.input_tokens, episode.output_tokens) for episode in episodes]


# ---- The interface ----


def test_scripted_model_matches_neither_extra() -> None:
    model = ScriptedModel([])
    assert not isinstance(model, SupportsTokenUsage)
    assert not isinstance(model, SupportsClose)


def test_served_model_matches_both_extras() -> None:
    model = _Served(ScriptedModel([]))
    assert isinstance(model, SupportsTokenUsage)
    assert isinstance(model, SupportsClose)


def test_counts_without_a_completeness_flag_are_not_usage() -> None:
    assert not isinstance(_CountsWithoutFlag(ScriptedModel([])), SupportsTokenUsage)


# ---- Token usage on the Episode ----


def test_complete_usage_is_recorded(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    case = make_case()
    model = _Served(_ideal(seed, case))
    episode = _episode(config, case, seed, settings, model)
    assert episode.status == "completed" and model.responses == 3
    assert _tokens([episode]) == [(3 * IN, 3 * OUT)]


def test_incomplete_usage_is_left_none(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    case = make_case()
    episode = _episode(
        config, case, seed, settings, _Served(_ideal(seed, case), usage_complete=False)
    )
    assert episode.status == "completed"
    assert _tokens([episode]) == [(None, None)]


@pytest.mark.parametrize("model", ["scripted", "counts_without_flag"])
def test_model_without_usage_records_none(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
    model: str,
) -> None:
    case = make_case()
    scripted = _ideal(seed, case)
    chosen = scripted if model == "scripted" else _CountsWithoutFlag(scripted)
    episode = _episode(config, case, seed, settings, chosen)
    assert episode.status == "completed"
    assert _tokens([episode]) == [(None, None)]


def test_error_episode_keeps_the_tokens_it_spent(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    model = _Served(fail=ValueError("vLLM response stopped at the token limit"))
    episode = _episode(config, make_case(), seed, settings, model)
    assert episode.status == "error"
    assert _tokens([episode]) == [(IN, OUT)]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("usage_complete", 1),
        ("usage_complete", "yes"),
        ("usage_complete", None),
        ("input_tokens", True),
        ("input_tokens", "12"),
        ("input_tokens", None),
        ("output_tokens", -1),
        ("output_tokens", 1.0),
    ],
)
def test_malformed_usage_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
    field: str,
    value: Any,
) -> None:
    case = make_case()
    model = _Reports(_ideal(seed, case), **{field: value})
    with pytest.raises(ValueError, match="usage_complete must be|token counts must be"):
        _episode(config, case, seed, settings, model)


def test_well_formed_fixed_usage_is_recorded_as_given(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    case = make_case()
    model = _Reports(_ideal(seed, case), input_tokens=0, output_tokens=7)
    assert _tokens([_episode(config, case, seed, settings, model)]) == [(0, 7)]


def test_counts_are_not_checked_when_usage_is_incomplete(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    case = make_case()
    model = _Reports(_ideal(seed, case), input_tokens="unknown", usage_complete=False)
    assert _tokens([_episode(config, case, seed, settings, model)]) == [(None, None)]


def test_run_episode_leaves_closing_to_its_caller(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    case = make_case()
    model = _Served(_ideal(seed, case))
    _episode(config, case, seed, settings, model)
    assert model.closes == 0


def test_fake_comparisons_record_no_tokens() -> None:
    comparison = fake_comparison("regressed")
    episodes = comparison.base.episodes + comparison.candidate.episodes
    assert set(_tokens(episodes)) == {(None, None)}


# ---- run_suite and compare close every model they build ----


def test_compare_closes_every_model_once_and_saves_its_tokens(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    built: dict[str, list[_Served]] = {"base": [], "candidate": []}
    out = tmp_path / "run"
    comparison = compare(
        config,
        suite,
        seed,
        base_model_for_case=_served(seed, built["base"]),
        candidate_model_for_case=_served(seed, built["candidate"]),
        base_settings=FAKE_BASE,
        candidate_settings=CANDIDATE,
        run_id="run-1",
        out_dir=out,
    )
    for run in (comparison.base, comparison.candidate):
        models = built[run.settings.arm]
        assert [model.closes for model in models] == [1] * len(suite.cases)
        assert _tokens(run.episodes) == [(m.input_tokens, m.output_tokens) for m in models]
        assert all(episode.input_tokens for episode in run.episodes)
    assert load_comparison(out, config, suite, seed) == comparison


def test_model_error_episodes_still_close_their_models(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    built: list[_Served] = []
    factory = _served(seed, built, fail=ValueError("vLLM returned a malformed tool call"))
    total = len(suite.cases)
    run = run_suite(config, suite, seed, factory, FAKE_BASE, "run-1", max_error_episodes=total)
    assert run.error_episodes == total
    assert [model.closes for model in built] == [1] * total
    assert set(_tokens(run.episodes)) == {(IN, OUT)}


def test_server_failure_closes_the_model_and_still_stops_the_run(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    built: list[_Served] = []
    factory = _served(seed, built, fail=ModelServerError("connection refused"))
    with pytest.raises(ModelServerError):
        run_suite(config, suite, seed, factory, FAKE_BASE, "run-1")
    assert [model.closes for model in built] == [1]


def test_failing_close_does_not_hide_a_server_failure(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    built: list[_Served] = []
    factory = _served(
        seed, built, fail=ModelServerError("connection refused"), close_error=OSError("socket")
    )
    with pytest.raises(ModelServerError):
        run_suite(config, suite, seed, factory, FAKE_BASE, "run-1")
    assert [model.closes for model in built] == [1]
    assert CLOSE_FAILED in caplog.text


def test_failing_close_is_logged_and_the_run_finishes(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    built: list[_Served] = []
    factory = _served(seed, built, close_error=OSError("socket already closed"))
    run = run_suite(config, suite, seed, factory, FAKE_BASE, "run-1")
    assert {episode.status for episode in run.episodes} == {"completed"}
    assert all(episode.input_tokens for episode in run.episodes)
    assert caplog.text.count(CLOSE_FAILED) == len(suite.cases)


def test_malformed_usage_stops_the_run_and_still_closes_the_model(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    built: list[_Served] = []
    with pytest.raises(ValueError, match="usage_complete must be"):
        run_suite(config, suite, seed, _served(seed, built, usage_complete="yes"), FAKE_BASE, "r")
    assert [model.closes for model in built] == [1]


def test_reused_model_is_refused_before_it_runs_again(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    shared = _Served(_ideal(seed, suite.cases[0]))
    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ValueError, match="already used in this run, for cs-002"):
        run_suite(config, suite, seed, lambda case: shared, FAKE_BASE, "r", partial_path=partial)
    assert (shared.responses, shared.closes) == (3, 1)
    assert [episode.case_id for episode, _ in read_partial(partial).cases] == ["cs-001"]


def test_reused_scripted_model_is_refused_too(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    shared = _ideal(seed, suite.cases[0])
    with pytest.raises(ValueError, match="already used in this run"):
        run_suite(config, suite, seed, lambda case: shared, FAKE_BASE, "run-1")


def test_resume_keeps_the_tokens_of_finished_cases(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    first: list[_Served] = []

    def server_dies_at_cs_004(case: Case) -> ChatModel:
        if case.case_id == "cs-004":
            return _Served(fail=ModelServerError("connection refused"))
        return _served(seed, first)(case)

    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ModelServerError):
        run_suite(config, suite, seed, server_dies_at_cs_004, FAKE_BASE, "r", partial_path=partial)
    second: list[_Served] = []
    run = run_suite(
        config,
        suite,
        seed,
        _served(seed, second),
        FAKE_BASE,
        "r",
        partial_path=partial,
        resume=True,
    )
    assert len(first) == 3 and len(second) == len(suite.cases) - 3
    assert _tokens(run.episodes) == [(m.input_tokens, m.output_tokens) for m in first + second]
