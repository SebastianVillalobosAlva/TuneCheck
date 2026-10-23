"""The server-error ceiling: a case the model server keeps failing on is not re-sent forever.

Each ModelServerError is recorded against its case in the partial file. Up to
max_server_errors_per_case of them, a resume sends the case again; one more
stops the run with ServerErrorLimitReached, which is not a ModelServerError.
Uses the scripted agents in tunecheck.sandbox.fakes, so no model is needed.
"""

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, Message, Suite, ToolSpec, WorkflowConfig
from tunecheck.sandbox import (
    ChatModel,
    Comparison,
    ModelServerError,
    ModelTurn,
    ServerErrorLimitReached,
    SuiteRun,
    compare,
    load_comparison,
    load_draft_suite,
    run_suite,
)
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, scripted_agent
from tunecheck.sandbox.partial import read_partial

CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="adapter-1")
Factory = Callable[[Case], ChatModel]


class _ServerFails:
    """A model whose server fails on this request, as a vLLM read timeout would."""

    def __init__(self, message: str) -> None:
        self._message = message

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        raise ModelServerError(self._message)


@pytest.fixture
def suite() -> Suite:
    """The committed workflow 1 suite."""
    return load_draft_suite("customer_support_v1")


def _server(
    seed: dict[str, Any],
    failures: dict[str, int | None],
    calls: list[str] | None = None,
) -> Factory:
    """The ideal agent, but the server fails on some cases, across every attempt using it.

    Args:
        seed: The seed state.
        failures: How many times the server fails each case before it answers;
            None for every time.
        calls: If given, each case the factory is asked for is appended.
    """
    sent: dict[str, int] = {}

    def factory(case: Case) -> ChatModel:
        if calls is not None:
            calls.append(case.case_id)
        if case.case_id in failures:
            sent[case.case_id] = sent.get(case.case_id, 0) + 1
            limit = failures[case.case_id]
            if limit is None or sent[case.case_id] <= limit:
                return _ServerFails(f"read timeout {sent[case.case_id]}")
        return scripted_agent(case, ideal_calls(seed, case), "Done.")

    return factory


def _ideal(
    seed: dict[str, Any],
    calls: list[str] | None = None,
) -> Factory:
    """The ideal agent; the server never fails."""
    return _server(seed, {}, calls)


def _crashes_on(
    seed: dict[str, Any],
    case_id: str,
) -> Factory:
    """A factory that crashes the harness itself when it reaches case_id."""

    def factory(case: Case) -> ChatModel:
        if case.case_id == case_id:
            raise ConnectionError("the harness died")
        return _ideal(seed)(case)

    return factory


def _attempt(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    factory: Factory,
    partial: Path,
    **options: Any,
) -> SuiteRun:
    """One attempt at the base arm, resuming partial as Platform will (fresh if it is new)."""
    return run_suite(
        config, suite, seed, factory, FAKE_BASE, "r", partial_path=partial, resume=True, **options
    )


def _lines(path: Path) -> list[dict[str, Any]]:
    """Every line of a partial file, split on newlines only, as JSON."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")[:-1]]


def _kinds(path: Path) -> list[str]:
    """The kind of each line of a partial file: conditions (the header), episode, server_error."""
    return [next(iter(line)) for line in _lines(path)]


def _after(
    suite: Suite,
    case_id: str,
) -> list[str]:
    """The suite's case ids from case_id on."""
    ids = [case.case_id for case in suite.cases]
    return ids[ids.index(case_id) :]


HEADER_AND_TWO_CASES = ["conditions", "episode", "episode"]


# ---- The ceiling, both ways ----


def test_a_case_the_server_always_fails_is_not_sent_again_past_the_ceiling(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """The round-3 review of PR #11: before this, every resume re-sent cs-003, forever."""
    partial, calls = tmp_path / "base.partial.jsonl", []
    factory = _server(seed, {"cs-003": None}, calls)
    for attempt in (1, 2):  # The default ceiling, 2, lets a resume send the case again.
        with pytest.raises(ModelServerError, match=f"read timeout {attempt}"):
            _attempt(config, suite, seed, factory, partial)
    with pytest.raises(ServerErrorLimitReached):
        _attempt(config, suite, seed, factory, partial)
    assert calls == ["cs-001", "cs-002", "cs-003", "cs-003", "cs-003"]

    calls.clear()
    with pytest.raises(ServerErrorLimitReached, match="cs-003: 3"):
        _attempt(config, suite, seed, factory, partial)
    assert calls == []  # Refused before the case is sent again.
    # Three server errors, none of them a finished case or an error episode.
    assert _kinds(partial) == HEADER_AND_TWO_CASES + ["server_error"] * 3


def test_the_ceiling_error_names_the_case_the_count_and_the_last_error(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Platform treats a RuntimeError as FAILED and resumes after a ModelServerError only."""
    partial = tmp_path / "base.partial.jsonl"
    factory = _server(seed, {"cs-003": None})
    for _ in range(2):
        with pytest.raises(ModelServerError):
            _attempt(config, suite, seed, factory, partial)
    with pytest.raises(ServerErrorLimitReached) as stopped:
        _attempt(config, suite, seed, factory, partial)

    error = stopped.value
    assert isinstance(error, RuntimeError) and not isinstance(error, ModelServerError)
    assert (error.arm, error.case_id, error.attempts, error.ceiling) == ("r base", "cs-003", 3, 2)
    assert error.last_error == "ModelServerError: read timeout 3"
    assert "model server errors on cs-003: 3" in str(error)
    assert "max_server_errors_per_case=2" in str(error)
    assert "read timeout 3" in str(error) and "read timeout 1" not in str(error)
    assert isinstance(error.__context__, ModelServerError)  # The server error that went past.


def test_under_the_ceiling_a_resume_sends_the_case_again_and_finishes(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    partial, calls = tmp_path / "base.partial.jsonl", []
    factory = _server(seed, {"cs-003": 2}, calls)  # The server recovers on the third try.
    for _ in range(2):
        with pytest.raises(ModelServerError):
            _attempt(config, suite, seed, factory, partial)
    calls.clear()
    run = _attempt(config, suite, seed, factory, partial)

    assert calls == _after(suite, "cs-003")  # cs-001 and cs-002 are not run again.
    assert run.error_episodes == 0  # A server error is never the model's error episode.
    assert run.scores == run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r").scores
    kinds = _kinds(partial)
    assert kinds == HEADER_AND_TWO_CASES + ["server_error"] * 2 + ["episode"] * 23
    assert len(read_partial(partial).cases) == 25  # The server errors finish no case.


def test_server_errors_count_per_case_not_per_run(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Four server errors in the run, but no case past 2: the run finishes."""
    partial = tmp_path / "base.partial.jsonl"
    factory = _server(seed, {"cs-002": 2, "cs-005": 2})
    for _ in range(4):
        with pytest.raises(ModelServerError):
            _attempt(config, suite, seed, factory, partial)
    run = _attempt(config, suite, seed, factory, partial)
    assert len(run.episodes) == 25 and run.error_episodes == 0
    assert len(read_partial(partial).server_errors) == 4


def test_a_ceiling_of_0_never_retries_and_a_higher_one_lets_the_run_finish(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """What to do at the ceiling: fix the server or raise the ceiling, then resume."""
    partial, calls = tmp_path / "base.partial.jsonl", []
    factory = _server(seed, {"cs-003": 1}, calls)
    with pytest.raises(ServerErrorLimitReached, match="cs-003: 1, more than"):
        _attempt(config, suite, seed, factory, partial, max_server_errors_per_case=0)
    calls.clear()
    with pytest.raises(ServerErrorLimitReached):
        _attempt(config, suite, seed, factory, partial, max_server_errors_per_case=0)
    assert calls == []

    run = _attempt(config, suite, seed, factory, partial, max_server_errors_per_case=1)
    assert calls == _after(suite, "cs-003")
    assert len(run.episodes) == 25 and run.error_episodes == 0


def test_a_lower_ceiling_on_resume_counts_the_earlier_server_errors(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    partial, calls = tmp_path / "base.partial.jsonl", []
    factory = _server(seed, {"cs-003": 2}, calls)
    for _ in range(2):
        with pytest.raises(ModelServerError):
            _attempt(config, suite, seed, factory, partial)
    calls.clear()
    with pytest.raises(ServerErrorLimitReached, match="cs-003: 2, more than"):
        _attempt(config, suite, seed, factory, partial, max_server_errors_per_case=1)
    assert calls == []


@pytest.mark.parametrize(
    ("ceiling", "raised"),
    [(0, ServerErrorLimitReached), (1, ModelServerError)],
    ids=["no retry", "one retry"],
)
def test_without_a_partial_file_the_ceiling_still_applies(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    ceiling: int,
    raised: type[Exception],
) -> None:
    """Nothing is recorded across calls, but 0 still means the first server error is final."""
    with pytest.raises(raised):
        run_suite(
            config,
            suite,
            seed,
            _server(seed, {"cs-003": None}),
            FAKE_BASE,
            "r",
            max_server_errors_per_case=ceiling,
        )


# ---- Crashes ----


def test_server_errors_survive_a_harness_crash(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """A crash between attempts neither loses a server error nor counts as one."""
    partial = tmp_path / "base.partial.jsonl"
    factory = _server(seed, {"cs-003": None})
    with pytest.raises(ModelServerError):
        _attempt(config, suite, seed, factory, partial, max_server_errors_per_case=1)
    with pytest.raises(ConnectionError):
        _attempt(config, suite, seed, _crashes_on(seed, "cs-003"), partial)
    with pytest.raises(ServerErrorLimitReached, match="cs-003: 2, more than"):
        _attempt(config, suite, seed, factory, partial, max_server_errors_per_case=1)


def test_a_server_error_line_cut_short_by_a_crash_is_not_counted(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """A crash can lose the one server error it was writing; it never adds one."""
    partial = tmp_path / "base.partial.jsonl"
    factory = _server(seed, {"cs-003": None})
    for _ in range(2):
        with pytest.raises(ModelServerError):
            _attempt(config, suite, seed, factory, partial)
    raw = partial.read_bytes()
    last_line = raw.rstrip(b"\n").rfind(b"\n") + 1
    partial.write_bytes(raw[: (last_line + len(raw)) // 2])  # Half of the second server error.
    assert len(read_partial(partial).server_errors) == 1

    with pytest.raises(ModelServerError, match="read timeout 3"):  # 2 counted, not past 2.
        _attempt(config, suite, seed, factory, partial)
    assert _kinds(partial) == HEADER_AND_TWO_CASES + ["server_error"] * 2  # The half is gone.
    with pytest.raises(ServerErrorLimitReached, match="cs-003: 3"):
        _attempt(config, suite, seed, factory, partial)


# ---- What resume refuses ----


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        (
            lambda line: line.update(case_id="cs-999"),
            "records a server error on cs-999, not a case",
        ),
        (lambda line: line.update(retries=0), "retries"),
        (lambda line: line.pop("error"), "error"),
    ],
    ids=["unknown case", "extra field", "no message"],
)
def test_a_tampered_server_error_line_is_refused_untouched(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    tamper: Callable[[dict[str, Any]], None],
    error: str,
) -> None:
    partial, calls = tmp_path / "base.partial.jsonl", []
    with pytest.raises(ModelServerError):
        _attempt(config, suite, seed, _server(seed, {"cs-003": None}), partial)
    lines = _lines(partial)
    tamper(lines[-1]["server_error"])
    partial.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    before = partial.read_bytes()

    with pytest.raises(ValueError, match=error):
        _attempt(config, suite, seed, _ideal(seed, calls), partial)
    assert calls == [] and partial.read_bytes() == before


def test_a_line_that_is_neither_a_case_nor_a_server_error_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ModelServerError):
        _attempt(config, suite, seed, _server(seed, {"cs-003": None}), partial)
    lines = _lines(partial)
    both = {**lines[1], **lines[-1]}  # A finished case that also claims a server error.
    partial.write_text(
        "".join(json.dumps(line) + "\n" for line in [*lines[:-1], both]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="server_error"):
        read_partial(partial)


@pytest.mark.parametrize("bad", [-1, True, 1.5, "2", None])
@pytest.mark.parametrize("ceiling", ["max_server_errors_per_case", "max_error_episodes"])
def test_error_ceilings_must_be_ints_of_0_or_more(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    ceiling: str,
    bad: Any,
) -> None:
    partial, out, calls = tmp_path / "base.partial.jsonl", tmp_path / "c", []
    with pytest.raises(ValueError, match=f"{ceiling} must be an int of 0 or more"):
        run_suite(
            config,
            suite,
            seed,
            _ideal(seed, calls),
            FAKE_BASE,
            "r",
            partial_path=partial,
            **{ceiling: bad},
        )
    with pytest.raises(ValueError, match=f"{ceiling} must be an int of 0 or more"):
        compare(
            config,
            suite,
            seed,
            base_model_for_case=_ideal(seed, calls),
            candidate_model_for_case=_ideal(seed, calls),
            base_settings=FAKE_BASE,
            candidate_settings=CANDIDATE,
            run_id="run-1",
            out_dir=out,
            **{ceiling: bad},
        )
    assert calls == [] and not partial.exists() and not out.exists()


# ---- Through compare, as Platform calls it ----


def test_compare_stops_retrying_a_case_and_resumes_once_the_ceiling_is_raised(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out, calls = tmp_path / "c", []
    failing = _server(seed, {"cs-004": None}, calls)

    def attempt(
        candidate: Factory,
        ceiling: int,
    ) -> Comparison:
        return compare(
            config,
            suite,
            seed,
            base_model_for_case=_ideal(seed),
            candidate_model_for_case=candidate,
            base_settings=FAKE_BASE,
            candidate_settings=CANDIDATE,
            run_id="run-1",
            out_dir=out,
            resume=True,
            max_server_errors_per_case=ceiling,
        )

    with pytest.raises(ModelServerError):
        attempt(failing, 1)
    with pytest.raises(ServerErrorLimitReached, match="run-1 candidate: .* cs-004: 2"):
        attempt(failing, 1)
    assert sorted(p.name for p in out.iterdir()) == ["base.json", "candidate.partial.jsonl"]
    calls.clear()
    with pytest.raises(ServerErrorLimitReached):
        attempt(failing, 1)
    assert calls == []

    resumed = attempt(_ideal(seed, calls), 2)  # The server is fixed, and the ceiling raised.
    assert calls == _after(suite, "cs-004")
    assert resumed.candidate.error_episodes == 0
    assert sorted(p.name for p in out.iterdir()) == ["base.json", "candidate.json"]
    assert load_comparison(out, config, suite, seed) == resumed
