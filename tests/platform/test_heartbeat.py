"""A run whose process died is reported as stalled; a run still working is not."""

import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tunecheck.platform import mcp_server
from tunecheck.platform.database import RunDatabase, RunNotFoundError
from tunecheck.platform.graph import run_request
from tunecheck.platform.handlers import RunContext, Step, stub_handlers
from tunecheck.platform.heartbeat import beating, stall_report
from tunecheck.platform.states import State

REQUEST = "audit the support adapter against Qwen3-8B on customer_support_v1"


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


@pytest.fixture
def run_id(db: RunDatabase) -> str:
    return db.create_run(REQUEST)


def _later(seconds: float) -> datetime:
    return datetime.now(UTC) + timedelta(seconds=seconds)


# The database


def test_a_run_that_never_beat_has_no_heartbeat(db: RunDatabase, run_id: str) -> None:
    assert db.last_heartbeat(run_id) is None


def test_a_beat_is_saved_and_the_next_one_replaces_it(db: RunDatabase, run_id: str) -> None:
    db.record_heartbeat(run_id)
    first = db.last_heartbeat(run_id)
    time.sleep(0.01)
    db.record_heartbeat(run_id)
    assert first is not None and db.last_heartbeat(run_id) > first


def test_a_beat_for_a_run_that_does_not_exist_is_refused(db: RunDatabase) -> None:
    with pytest.raises(RunNotFoundError):
        db.record_heartbeat("no-such-run")


# The beating block


def test_a_beat_is_saved_at_the_start_and_again_while_the_block_runs(
    db: RunDatabase,
    run_id: str,
) -> None:
    with beating(db, run_id, 0.01):
        started = db.last_heartbeat(run_id)
        assert started is not None
        time.sleep(0.1)
        assert db.last_heartbeat(run_id) > started


def test_no_beat_is_saved_after_the_block_ends_and_its_thread_is_gone(
    db: RunDatabase,
    run_id: str,
) -> None:
    with beating(db, run_id, 0.01):
        time.sleep(0.03)
    last = db.last_heartbeat(run_id)
    time.sleep(0.05)
    assert db.last_heartbeat(run_id) == last
    assert not [t for t in threading.enumerate() if t.name.startswith("heartbeat-")]


def test_the_thread_stops_when_the_work_raises(db: RunDatabase, run_id: str) -> None:
    with pytest.raises(RuntimeError, match="boom"), beating(db, run_id, 0.01):
        raise RuntimeError("boom")
    assert not [t for t in threading.enumerate() if t.name.startswith("heartbeat-")]


def test_a_beat_that_cannot_be_saved_does_not_stop_the_work(
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done = []
    with beating(db, "no-such-run", 0.01):  # Every beat raises RunNotFoundError.
        time.sleep(0.05)
        done.append(1)
    assert done == [1]


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf"), True, "30"])
def test_a_bad_interval_is_refused(db: RunDatabase, run_id: str, interval: Any) -> None:
    with pytest.raises(ValueError, match="interval_s"), beating(db, run_id, interval):
        pass


# Reading it back


def test_a_run_that_just_moved_is_not_stalled(db: RunDatabase, run_id: str) -> None:
    report = stall_report(db, run_id, 300)
    assert report["stalled"] is False and report["last_heartbeat"] is None


def test_a_run_silent_for_longer_than_the_limit_is_stalled(db: RunDatabase, run_id: str) -> None:
    report = stall_report(db, run_id, 300, now=_later(301))
    assert report["stalled"] is True
    assert report["silent_s"] >= 300 and report["stall_after_s"] == 300


def test_a_run_silent_for_exactly_the_limit_is_not_stalled(db: RunDatabase, run_id: str) -> None:
    moved = datetime.fromisoformat(db.transitions(run_id)[-1].created_at)
    assert stall_report(db, run_id, 300, now=moved + timedelta(seconds=300))["stalled"] is False


def test_a_late_heartbeat_keeps_an_old_move_from_looking_stalled(
    db: RunDatabase,
    run_id: str,
) -> None:
    db.record_heartbeat(run_id)
    assert stall_report(db, run_id, 300, now=_later(250))["stalled"] is False
    assert stall_report(db, run_id, 300, now=_later(350))["stalled"] is True


def test_an_old_heartbeat_does_not_hide_a_newer_move(db: RunDatabase, run_id: str) -> None:
    db.record_heartbeat(run_id)
    time.sleep(0.02)
    db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "ok", {})
    report = stall_report(db, run_id, 300, now=_later(299))
    assert report["last_move_at"] > report["last_heartbeat"] and report["stalled"] is False


@pytest.mark.parametrize("limit", [0, -5, float("nan"), float("inf")])
def test_a_bad_limit_is_refused(db: RunDatabase, run_id: str, limit: float) -> None:
    with pytest.raises(ValueError, match="stall_after_s"):
        stall_report(db, run_id, limit)


def test_an_unknown_run_is_refused(db: RunDatabase) -> None:
    with pytest.raises(RunNotFoundError):
        stall_report(db, "no-such-run")


def test_reading_a_stall_does_not_move_the_run(db: RunDatabase, run_id: str) -> None:
    before = db.transitions(run_id)
    stall_report(db, run_id, 1, now=_later(10_000))
    assert db.transitions(run_id) == before and db.terminal_state(run_id) is None


# What the tools say


def test_a_running_run_reports_whether_it_stalled(db: RunDatabase, run_id: str) -> None:
    quiet = mcp_server._status(db, run_id, stall_after_s=0.01)
    time.sleep(0.05)
    stalled = mcp_server._status(db, run_id, stall_after_s=0.01)
    fresh = mcp_server._status(db, run_id, stall_after_s=300)
    assert quiet["status"] == stalled["status"] == "running"
    assert stalled["stalled"] is True and fresh["stalled"] is False


def test_an_ended_run_is_never_stalled(db: RunDatabase) -> None:
    handlers = stub_handlers()
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.AWAITING_APPROVAL  # Waiting for a person, not stalled.
    status = mcp_server._status(db, end.run_id, stall_after_s=0.001)
    assert status["status"] == "waiting" and "stalled" not in status
    failed = db.create_run(REQUEST)
    db.fail_run(failed, "stopped")
    ended = mcp_server._status(db, failed, stall_after_s=0.001)
    assert ended["status"] == "ended" and "stalled" not in ended


def test_a_bad_stall_limit_on_the_command_line_is_refused() -> None:
    with pytest.raises(SystemExit):
        mcp_server._parse_args(["--db", "x.db", "--fake-run", "--stall-after-s", "0"])


# In a real run


def test_a_handler_is_beating_while_it_works_and_the_thread_ends_with_the_run(
    db: RunDatabase,
) -> None:
    seen: list[Any] = []

    def slow(run: RunContext) -> Step:
        seen.append(db.last_heartbeat(run.run_id))
        time.sleep(0.1)
        seen.append(db.last_heartbeat(run.run_id))
        return Step(State.DATA, "ok")

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = slow
    end = run_request(REQUEST, db, handlers, heartbeat_interval_s=0.01)
    assert end.run_id
    assert seen[0] is not None and seen[1] > seen[0]
    assert not [t for t in threading.enumerate() if t.name.startswith("heartbeat-")]
