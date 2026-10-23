"""Model lifecycle: token usage recorded on the Episode, and every model run_suite builds closed.

A model only needs respond(). One that counts its tokens (SupportsTokenUsage)
must start fresh and has a complete count recorded; one that can be closed
(SupportsClose) is closed by run_suite after its episode, whatever the outcome.
ScriptedModel is neither.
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
# Tokens a counting model adds for each response, as a server's usage field would.
IN, OUT = 100, 10
CLOSE_FAILED = "closing the model failed"
INCOMPLETE = "token usage incomplete"
# What a close() may raise. "Logged, never raised" must hold for each of them.
CLOSE_ERRORS = [
    OSError("socket already closed"),
    RuntimeError("client already closed"),
    ModelServerError("server gone"),
]


class _Served:
    """A stand-in for a served model: it counts tokens per response and can be closed.

    It starts fresh, at zero tokens with complete usage.

    Args:
        inner: The model whose turns it returns. Not needed when fail is set
            and fail_on is 1.
        fail: Raised from response fail_on onwards, after counting that
            response's tokens, as a reply cut off at the token limit still
            reports its usage.
        fail_on: The first response that raises fail.
        usage_complete: The value usage_complete takes once the model has
            answered. False plays a server that left usage out of a response;
            anything but a bool plays a broken adapter.
        close_error: Raised by close, after counting the close.
    """

    def __init__(
        self,
        inner: ChatModel | None = None,
        fail: Exception | None = None,
        fail_on: int = 1,
        usage_complete: Any = True,
        close_error: Exception | None = None,
    ) -> None:
        self._inner = inner
        self._fail = fail
        self._fail_on = fail_on
        self._usage_complete_later = usage_complete
        self._close_error = close_error
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_complete = True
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
        self.usage_complete = self._usage_complete_later
        if self._fail is not None and self.responses >= self._fail_on:
            raise self._fail
        return self._inner.respond(messages, tools)

    def close(self) -> None:
        self.closes += 1
        if self._close_error is not None:
            raise self._close_error


class _Reports:
    """A model that starts fresh, then reports these usage values once it has answered."""

    def __init__(
        self,
        inner: ChatModel,
        input_tokens: Any = 1,
        output_tokens: Any = 1,
        usage_complete: Any = True,
    ) -> None:
        self._inner = inner
        self._later = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "usage_complete": usage_complete,
        }
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_complete = True

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        turn = self._inner.respond(messages, tools)
        for name, value in self._later.items():
            setattr(self, name, value)
        return turn


class _ReadOnlyUsage:
    """A model that exposes its usage as read-only properties, which the protocol allows."""

    def __init__(self, inner: ChatModel) -> None:
        self._inner = inner
        self._responses = 0

    @property
    def input_tokens(self) -> int:
        return IN * self._responses

    @property
    def output_tokens(self) -> int:
        return OUT * self._responses

    @property
    def usage_complete(self) -> bool:
        return True

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        self._responses += 1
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


def _cached(
    seed: dict[str, Any],
    options_for: dict[str, dict[str, Any]] | None = None,
) -> Callable[[Case], ChatModel]:
    """A broken factory: it builds one served model per case and hands it back on every call.

    options_for maps a case id to _Served options for that case's model.
    """
    cache: dict[str, _Served] = {}

    def factory(case: Case) -> ChatModel:
        if case.case_id not in cache:
            options = (options_for or {}).get(case.case_id, {})
            cache[case.case_id] = _Served(_ideal(seed, case), **options)
        return cache[case.case_id]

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


def test_read_only_usage_properties_are_usage(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    case = make_case()
    model = _ReadOnlyUsage(_ideal(seed, case))
    assert isinstance(model, SupportsTokenUsage)
    assert _tokens([_episode(config, case, seed, settings, model)]) == [(3 * IN, 3 * OUT)]


# ---- Token usage on the Episode ----


def test_complete_usage_is_recorded(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    case = make_case()
    model = _Served(_ideal(seed, case))
    episode = _episode(config, case, seed, settings, model)
    assert episode.status == "completed" and model.responses == 3
    assert _tokens([episode]) == [(3 * IN, 3 * OUT)]
    assert INCOMPLETE not in caplog.text


def test_incomplete_usage_is_left_none_and_logged(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    case = make_case()
    model = _Served(_ideal(seed, case), usage_complete=False)
    episode = _episode(config, case, seed, settings, model)
    assert episode.status == "completed"
    assert _tokens([episode]) == [(None, None)]
    assert f"episode ep-test: {INCOMPLETE}" in caplog.text


@pytest.mark.parametrize("model", ["scripted", "counts_without_flag"])
def test_model_without_usage_records_none_and_logs_nothing(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
    caplog: pytest.LogCaptureFixture,
    model: str,
) -> None:
    caplog.set_level(logging.WARNING)
    case = make_case()
    scripted = _ideal(seed, case)
    chosen = scripted if model == "scripted" else _CountsWithoutFlag(scripted)
    episode = _episode(config, case, seed, settings, chosen)
    assert episode.status == "completed"
    assert _tokens([episode]) == [(None, None)]
    assert caplog.text == ""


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


@pytest.mark.parametrize("start", [(1, 0, True), (0, 1, True), (0, 0, False)])
def test_model_that_has_already_counted_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
    start: tuple[int, int, bool],
) -> None:
    case = make_case()
    model = _Served(_ideal(seed, case))
    model.input_tokens, model.output_tokens, model.usage_complete = start
    with pytest.raises(ValueError, match="so it has run before"):
        _episode(config, case, seed, settings, model)
    assert model.responses == 0


def test_second_episode_on_one_model_is_refused_not_summed(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    case = make_case()
    model = _Served(_ideal(seed, case))
    first = _episode(config, case, seed, settings, model)
    with pytest.raises(ValueError, match="so it has run before"):
        _episode(config, case, seed, settings, model)
    assert _tokens([first]) == [(3 * IN, 3 * OUT)] and model.responses == 3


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


def test_models_without_close_or_usage_log_nothing(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    run = run_suite(config, suite, seed, lambda case: _ideal(seed, case), FAKE_BASE, "run-1")
    assert set(_tokens(run.episodes)) == {(None, None)}
    assert caplog.text == ""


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


@pytest.mark.parametrize("close_error", CLOSE_ERRORS, ids=lambda e: type(e).__name__)
def test_failing_close_does_not_hide_a_server_failure(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
    close_error: Exception,
) -> None:
    caplog.set_level(logging.WARNING)
    built: list[_Served] = []
    fail = ModelServerError("connection refused")
    factory = _served(seed, built, fail=fail, close_error=close_error)
    with pytest.raises(ModelServerError) as raised:
        run_suite(config, suite, seed, factory, FAKE_BASE, "run-1")
    assert raised.value is fail
    assert [model.closes for model in built] == [1]
    assert CLOSE_FAILED in caplog.text


@pytest.mark.parametrize("close_error", CLOSE_ERRORS, ids=lambda e: type(e).__name__)
def test_failing_close_is_logged_and_the_run_finishes(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
    close_error: Exception,
) -> None:
    caplog.set_level(logging.WARNING)
    built: list[_Served] = []
    factory = _served(seed, built, close_error=close_error)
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


# ---- A model never runs twice ----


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


def test_compare_refuses_a_model_the_base_arm_used(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    cached = _cached(seed)
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="so it has run before"):
        compare(
            config,
            suite,
            seed,
            base_model_for_case=cached,
            candidate_model_for_case=cached,
            base_settings=FAKE_BASE,
            candidate_settings=CANDIDATE,
            run_id="run-1",
            out_dir=out,
        )
    assert (out / "base.json").exists()
    assert read_partial(out / "candidate.partial.jsonl").cases == []


def test_resume_refuses_the_model_that_met_the_server_failure(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    # The server fails on cs-004's second request, after its first reply was counted.
    server_down = {"fail": ModelServerError("HTTP 503"), "fail_on": 2}
    cached = _cached(seed, {"cs-004": server_down})
    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ModelServerError):
        run_suite(config, suite, seed, cached, FAKE_BASE, "r", partial_path=partial)
    with pytest.raises(ValueError, match="so it has run before"):
        run_suite(config, suite, seed, cached, FAKE_BASE, "r", partial_path=partial, resume=True)
    finished = [episode.case_id for episode, _ in read_partial(partial).cases]
    assert finished == ["cs-001", "cs-002", "cs-003"]
    fixed = _served(seed, [])
    run = run_suite(config, suite, seed, fixed, FAKE_BASE, "r", partial_path=partial, resume=True)
    assert run.error_episodes == 0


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
