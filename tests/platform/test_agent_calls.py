"""Every call an agent makes to its model is logged (decision 0009, hard rule 8).

Each rule from both sides: what must be saved, and what must be refused or
saved as unknown rather than as zero.
"""

import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from tunecheck.platform.agent_calls import AgentCallLog, RecordedAgentModel, calls_usage
from tunecheck.platform.database import AgentCall, RunDatabase, RunNotFoundError, Usage
from tunecheck.platform.states import State

MODEL_NAME = "google/gemma-4-e4b-it@abc123, bf16"


@dataclass(frozen=True)
class _Turn:
    text: str = "ok"
    input_tokens: Any = 100
    output_tokens: Any = 20


class _Model:
    """A model that answers with fixed turns, or raises the error it is given."""

    name = MODEL_NAME

    def __init__(self, *turns: Any) -> None:
        self.turns = list(turns)
        self.seen: list[Any] = []

    def respond(self, messages: Any, tools: Any) -> Any:
        self.seen.append((messages, tools))
        turn = self.turns.pop(0)
        if isinstance(turn, BaseException):
            raise turn
        return turn


class _Clock:
    """Each reading is the next number in the list."""

    def __init__(self, *readings: float) -> None:
        self.readings = list(readings)

    def __call__(self) -> float:
        return self.readings.pop(0)


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


@pytest.fixture
def run_id(db: RunDatabase) -> str:
    return db.create_run("audit an adapter")


def _call(run_id: str, **fields: Any) -> AgentCall:
    values: dict[str, Any] = {
        "run_id": run_id,
        "state": State.INVESTIGATE,
        "agent": "auditor",
        "model": MODEL_NAME,
        "instance": "agents-vm",
        "seconds": 1.5,
        "input_tokens": 100,
        "output_tokens": 20,
    }
    return AgentCall(**(values | fields))


def _recorded(db: RunDatabase, run_id: str, model: Any, clock: _Clock) -> RecordedAgentModel:
    return RecordedAgentModel(
        model,
        save=db.record_agent_call,
        run_id=run_id,
        state=State.INVESTIGATE,
        agent="auditor",
        instance="agents-vm",
        clock=clock,
    )


# The database


def test_a_call_reads_back_as_saved_with_unknown_tokens_kept_unknown(
    db: RunDatabase, run_id: str
) -> None:
    db.record_agent_call(_call(run_id))
    db.record_agent_call(_call(run_id, input_tokens=None, output_tokens=None, error="boom"))
    first, second = db.agent_calls(run_id)
    assert replace(first, created_at="") == _call(run_id)
    assert first.created_at  # The database stamps the time.
    assert (second.input_tokens, second.output_tokens, second.error) == (None, None, "boom")


def test_calls_are_kept_per_run(db: RunDatabase, run_id: str) -> None:
    other = db.create_run("another")
    db.record_agent_call(_call(run_id))
    assert db.agent_calls(other) == []
    assert len(db.agent_calls(run_id)) == 1


@pytest.mark.parametrize(
    ("fields", "names"),
    [
        ({"model": ""}, "model"),
        ({"instance": "  "}, "instance"),
        ({"agent": None}, "agent"),
        ({"state": "INVESTIGATE"}, "state"),
        ({"seconds": -0.1}, "seconds"),
        ({"seconds": float("nan")}, "seconds"),
        ({"input_tokens": -1}, "input_tokens"),
        ({"output_tokens": True}, "output_tokens"),
        ({"input_tokens": 1.5}, "input_tokens"),
        ({"error": ""}, "error"),
        ({"error": "boom"}, "no reported tokens"),
    ],
)
def test_a_bad_call_is_refused_and_nothing_is_saved(
    db: RunDatabase, run_id: str, fields: dict[str, Any], names: str
) -> None:
    with pytest.raises(ValueError, match=names):
        db.record_agent_call(_call(run_id, **fields))
    assert db.agent_calls(run_id) == []


def test_a_call_for_a_run_that_does_not_exist_is_refused(db: RunDatabase) -> None:
    with pytest.raises(RunNotFoundError):
        db.record_agent_call(_call("no-such-run"))
    with pytest.raises(RunNotFoundError):
        db.agent_calls("no-such-run")


def test_a_call_can_be_saved_after_the_run_ended(db: RunDatabase, run_id: str) -> None:
    db.fail_run(run_id, "stopped")
    db.record_agent_call(_call(run_id))
    assert len(db.agent_calls(run_id)) == 1


def test_the_new_table_reaches_an_older_file(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    run_id = RunDatabase(path).create_run("old")
    with sqlite3.connect(path) as conn:
        # Back to schema 4: before agent_calls (5), handler_runs.started_at (6), heartbeats (7).
        conn.execute("DROP TABLE heartbeats")
        conn.execute("ALTER TABLE handler_runs DROP COLUMN started_at")
        conn.execute("DROP TABLE agent_calls")
        conn.execute("PRAGMA user_version = 4")
    db = RunDatabase(path)
    db.record_agent_call(_call(run_id))
    assert len(db.agent_calls(run_id)) == 1


# The recorder


def test_each_call_is_saved_with_its_seconds_and_tokens_and_the_turn_passes_through(
    db: RunDatabase, run_id: str
) -> None:
    turn = _Turn()
    model = _Model(turn, _Turn(input_tokens=130, output_tokens=5))
    recorded = _recorded(db, run_id, model, _Clock(10.0, 12.5, 20.0, 20.25))
    assert recorded.name == MODEL_NAME
    assert recorded.respond([{"role": "user", "content": "hi"}], []) is turn
    recorded.respond([], [{"name": "t"}])
    assert model.seen[1] == ([], [{"name": "t"}])  # Sent on unchanged.
    first, second = db.agent_calls(run_id)
    assert (first.seconds, first.input_tokens, first.output_tokens) == (2.5, 100, 20)
    assert (second.seconds, second.input_tokens, second.output_tokens) == (0.25, 130, 5)
    assert (first.model, first.instance, first.agent) == (MODEL_NAME, "agents-vm", "auditor")
    assert first.state is State.INVESTIGATE and first.error is None


@pytest.mark.parametrize("count", [None, -3, True, "100", 2.0])
def test_a_token_count_the_server_did_not_report_is_saved_as_unknown_not_zero(
    db: RunDatabase, run_id: str, count: Any
) -> None:
    recorded = _recorded(db, run_id, _Model(_Turn(input_tokens=count)), _Clock(0.0, 1.0))
    recorded.respond([], [])
    [call] = db.agent_calls(run_id)
    assert call.input_tokens is None
    assert call.output_tokens == 20


def test_a_turn_with_no_token_fields_is_saved_as_unknown(db: RunDatabase, run_id: str) -> None:
    recorded = _recorded(db, run_id, _Model(object()), _Clock(0.0, 1.0))
    recorded.respond([], [])
    [call] = db.agent_calls(run_id)
    assert (call.input_tokens, call.output_tokens) == (None, None)


def test_a_failed_call_is_saved_with_its_error_and_the_same_error_goes_on(
    db: RunDatabase, run_id: str
) -> None:
    error = RuntimeError("HTTP 503: model loading")
    recorded = _recorded(db, run_id, _Model(error), _Clock(5.0, 35.0))
    with pytest.raises(RuntimeError) as raised:
        recorded.respond([], [])
    assert raised.value is error
    [call] = db.agent_calls(run_id)
    assert call.seconds == 30.0
    assert call.error == "RuntimeError: HTTP 503: model loading"
    assert (call.input_tokens, call.output_tokens) == (None, None)


def test_a_long_error_is_cut_to_a_short_line(db: RunDatabase, run_id: str) -> None:
    recorded = _recorded(db, run_id, _Model(ValueError("x" * 2000)), _Clock(0.0, 1.0))
    with pytest.raises(ValueError):
        recorded.respond([], [])
    [call] = db.agent_calls(run_id)
    assert call.error is not None and len(call.error) == 500


def test_a_call_that_cannot_be_saved_stops_the_agent_rather_than_go_unlogged(
    db: RunDatabase,
) -> None:
    recorded = _recorded(db, "no-such-run", _Model(_Turn()), _Clock(0.0, 1.0))
    with pytest.raises(RunNotFoundError):
        recorded.respond([], [])


def _log(save: Any, rate: float | None = 3600.0) -> AgentCallLog:
    return AgentCallLog(
        save,
        run_id="r",
        state=State.EVAL_DRAFT,
        agent="eval_builder",
        instance="vm",
        gpu_usd_per_hour=rate,
    )


def test_a_call_log_saves_counts_and_prices_its_calls() -> None:
    saved: list[AgentCall] = []
    log = _log(saved.append)
    assert len(log) == 0 and log.usage() == Usage()
    log.wrap(_Model(_Turn())).respond([], [])
    log.check_saved()
    assert len(log) == len(saved) == 1 and saved[0].agent == "eval_builder"
    assert log.usage() == calls_usage(saved, 3600.0)


def test_a_call_log_remembers_an_unsaved_call_even_if_the_agent_hides_the_error() -> None:
    def locked(call: AgentCall) -> None:
        raise OSError("disk full")

    log = _log(locked)
    with pytest.raises(OSError, match="disk full"):
        log.wrap(_Model(_Turn())).respond([], [])
    assert len(log) == 0 and log.usage() is None  # Unknown, never 0.
    with pytest.raises(OSError, match="disk full"):
        log.check_saved()


def test_a_call_log_needs_somewhere_to_save() -> None:
    with pytest.raises(ValueError, match="record_agent_call"):
        _log(None)


# Spend


def test_no_calls_spent_nothing(run_id: str) -> None:
    assert calls_usage([], None) == Usage()
    assert calls_usage([], 1.0) == Usage()


def test_spend_is_the_tokens_and_the_seconds_at_the_hourly_rate(run_id: str) -> None:
    calls = [_call(run_id, seconds=1800.0), _call(run_id, seconds=1800.0, input_tokens=50)]
    usage = calls_usage(calls, 0.5)
    assert usage == Usage(gpu_usd=0.5, input_tokens=150, output_tokens=40)
    assert usage is not None and usage.hosted_api_usd == 0


def test_a_free_instance_spends_zero_dollars_but_keeps_its_tokens(run_id: str) -> None:
    assert calls_usage([_call(run_id)], 0.0) == Usage(input_tokens=100, output_tokens=20)


def test_spend_is_unknown_when_the_rate_is_unknown(run_id: str) -> None:
    assert calls_usage([_call(run_id)], None) is None


@pytest.mark.parametrize(
    "unknown",
    [
        {"input_tokens": None},
        {"output_tokens": None},
        {"input_tokens": None, "output_tokens": None, "error": "boom"},
    ],
)
def test_spend_is_unknown_when_any_call_has_unknown_tokens(
    run_id: str, unknown: dict[str, Any]
) -> None:
    calls = [_call(run_id), _call(run_id, **unknown)]
    assert calls_usage(calls, 1.0) is None
