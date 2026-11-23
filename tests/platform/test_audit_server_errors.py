"""AUDIT_RUN ends in FAILED, saying why, when the model server keeps failing a case."""

from pathlib import Path

import pytest

from tunecheck.platform.database import RunDatabase, Transition
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.integration import Comparer, fake_run_handlers
from tunecheck.platform.orchestrator import server_error_limit_step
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
