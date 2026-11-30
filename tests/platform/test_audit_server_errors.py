"""AUDIT_RUN ends in FAILED, saying why, when the model server keeps failing a case."""

from collections.abc import Callable
from pathlib import Path

import pytest

from tunecheck.platform.database import RunDatabase, Transition
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.integration import Comparer, fake_run_handlers
from tunecheck.platform.orchestrator import (
    MAX_RETRY_WAIT_S,
    retry_server_errors,
    server_error_limit_step,
    server_unavailable_step,
)
from tunecheck.platform.states import State
from tunecheck.sandbox import Comparison, ModelServerError, ServerErrorLimitReached

REQUEST = "Fine-tune Qwen3-8B on our support tickets."


def _limit() -> ServerErrorLimitReached:
    return ServerErrorLimitReached(
        "run-1", "candidate", "case-07", 3, 2, "ConnectionError: refused"
    )


def _raise(
    exc: Exception,
) -> Comparer:
    def compare(
        candidate: str,
        run_id: str,
        run_dir: Path,
    ) -> Comparison:
        raise exc

    return compare


def _audit_end(
    tmp_path: Path,
    exc: Exception,
) -> tuple[Transition, list[Transition]]:
    db = RunDatabase(tmp_path / "runs.db")
    handlers = fake_run_handlers(tmp_path / "runs", compare=_raise(exc))
    end = run_with_fake_approvals(REQUEST, db, handlers)
    rows = db.transitions(end.run_id)
    return end, rows


def test_the_step_names_the_case_and_says_no_episode_was_recorded() -> None:
    step = server_error_limit_step(_limit())
    assert step.next_state is State.FAILED
    assert step.usage is None
    assert "case case-07 in the candidate arm" in step.reason
    assert "no episode or score was recorded" in step.reason
    assert "start a new run" in step.reason
    assert step.outputs == {
        "failure_kind": "server_error_limit",
        "arm": "candidate",
        "case_id": "case-07",
        "server_errors": 3,
        "max_server_errors_per_case": 2,
        "last_error": "ConnectionError: refused",
    }


def test_a_server_error_limit_at_audit_run_fails_the_run_with_its_record(
    tmp_path: Path,
) -> None:
    end, rows = _audit_end(tmp_path, _limit())
    assert end.to_state is State.FAILED
    assert end.from_state is State.AUDIT_RUN
    assert end.outputs["failure_kind"] == "server_error_limit"
    assert end.outputs["case_id"] == "case-07"
    assert "start a new run" in end.reason
    assert not any(row.from_state is State.INVESTIGATE for row in rows)


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("candidate: 3 of the first 5 episodes ended in a model error"),
        ModelServerError("connection refused"),
    ],
)
def test_other_audit_errors_are_not_called_a_server_error_limit(
    tmp_path: Path,
    exc: Exception,
) -> None:
    end, _ = _audit_end(tmp_path, exc)
    assert end.to_state is State.FAILED
    assert end.from_state is State.AUDIT_RUN
    assert f"AUDIT_RUN handler raised {type(exc).__name__}" in end.reason
    assert "failure_kind" not in end.outputs


def _flaky(
    errors: int,
    calls: list[int],
) -> Callable[[], str]:
    """Raises a ModelServerError on its first `errors` calls, then returns "done"."""

    def attempt() -> str:
        calls.append(len(calls) + 1)
        if len(calls) <= errors:
            raise ModelServerError(f"down on call {len(calls)}")
        return "done"

    return attempt


def test_retry_returns_once_the_server_recovers_and_waits_longer_each_time() -> None:
    calls: list[int] = []
    sleeps: list[float] = []
    assert retry_server_errors(_flaky(2, calls), 3, 1.5, sleeps.append) == ("done", 3)
    assert calls == [1, 2, 3]
    assert sleeps == [1.5, 3.0]


def test_retry_says_one_attempt_when_the_first_call_works() -> None:
    assert retry_server_errors(_flaky(0, []), 3, 1.5, lambda _: None) == ("done", 1)


def test_no_single_wait_is_longer_than_the_cap() -> None:
    sleeps: list[float] = []
    retry_server_errors(_flaky(11, []), 12, 30, sleeps.append)
    assert sleeps[:4] == [30, 60, 120, 240]
    assert max(sleeps) == MAX_RETRY_WAIT_S


def test_retry_also_sends_again_after_an_error_it_is_told_is_retryable() -> None:
    calls: list[int] = []

    def attempt() -> str:
        calls.append(1)
        if len(calls) == 1:
            raise LookupError("server still loading")
        return "done"

    assert retry_server_errors(attempt, 3, 0, lambda _: None, (LookupError,)) == ("done", 2)


def test_retry_raises_the_last_server_error_when_attempts_run_out() -> None:
    calls: list[int] = []
    sleeps: list[float] = []
    with pytest.raises(ModelServerError, match="down on call 2"):
        retry_server_errors(_flaky(5, calls), 2, 0, sleeps.append)
    assert calls == [1, 2]
    assert sleeps == [0]


@pytest.mark.parametrize("exc", [_limit(), RuntimeError("model errors"), ValueError("bad")])
def test_retry_never_sends_again_after_anything_but_a_server_error(
    exc: Exception,
) -> None:
    calls: list[int] = []

    def attempt() -> str:
        calls.append(1)
        raise exc

    with pytest.raises(type(exc)):
        retry_server_errors(attempt, 5, 0, lambda _: None)
    assert calls == [1]


@pytest.mark.parametrize(
    ("max_attempts", "wait_s"),
    [
        (0, 1.0),
        (True, 1.0),
        ("2", 1.0),
        (1.5, 1.0),
        (2, -1.0),
        (2, float("nan")),
        (2, float("inf")),
        (2, True),
    ],
)
def test_retry_refuses_bad_limits_before_calling_anything(
    max_attempts: object,
    wait_s: object,
) -> None:
    calls: list[int] = []
    with pytest.raises(ValueError):
        retry_server_errors(_flaky(0, calls), max_attempts, wait_s)  # type: ignore[arg-type]
    assert calls == []


def test_the_unavailable_step_reports_unknown_spend_and_the_attempts() -> None:
    step = server_unavailable_step(ModelServerError("vLLM HTTP 503"), 4)
    assert step.next_state is State.FAILED
    assert step.usage is None
    assert step.outputs == {
        "failure_kind": "server_unavailable",
        "attempts": 4,
        "last_error": "ModelServerError: vLLM HTTP 503",
    }
    assert "start a new run" in step.reason
