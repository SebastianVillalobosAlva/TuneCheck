"""Time and money: what each run spent, with training kept apart.

Each test plays a run whose record could lie: spend on a refused move, a crash
whose cost is unknown, a slow branch that makes the other look slow, a retry
that is paid for twice, and a run that must stop at its budget.
"""

import logging
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tunecheck import main as cli
from tunecheck.platform.database import RunDatabase, RunNotFoundError, Usage
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.graph import build_graph, run_request
from tunecheck.platform.handlers import RunContext, Step, stub_handlers
from tunecheck.platform.states import State

REQUEST = "fine-tune Qwen3-8B on support tickets for customer_support_v1"


def _handler_elapsed(
    db: RunDatabase,
    state: State,
) -> list[float]:
    """Saved elapsed seconds for one state's handler."""
    with sqlite3.connect(db.path) as conn:
        rows = conn.execute("SELECT elapsed_s FROM handler_runs WHERE state = ?", (state,))
        return [row[0] for row in rows]


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


# What gets measured


def test_a_stub_run_records_one_handler_run_per_state_it_visited(db: RunDatabase) -> None:
    end = run_with_fake_approvals(REQUEST, db)
    measured = db.measurements(end.run_id)
    assert measured.handler_runs == 11  # Every happy-path state but CONFIGURED and DONE.
    assert measured.unreported_usage == []
    assert measured.total_usd == 0
    assert measured.training_retries == 0
    assert measured.end_to_end_s > 0


def test_a_slow_branch_does_not_make_the_other_branch_look_slow(db: RunDatabase) -> None:
    def slow(run: RunContext) -> Step:
        time.sleep(0.2)
        return Step(State.DATA, "checked", Usage())

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = slow
    run_request(REQUEST, db, handlers)
    assert _handler_elapsed(db, State.PREFLIGHT)[0] >= 0.2
    assert _handler_elapsed(db, State.EVAL_DRAFT)[0] < 0.1


def test_training_is_reported_apart_from_the_comparison(db: RunDatabase) -> None:
    def train(run: RunContext) -> Step:
        time.sleep(0.05)
        usage = Usage(gpu_usd=2.5, input_tokens=9)
        return Step(State.AUDIT_RUN, "adapter ready", usage)

    handlers = stub_handlers()
    handlers[State.TRAINING] = train
    handlers[State.AUDIT_RUN] = lambda run: Step(State.INVESTIGATE, "scored", Usage(gpu_usd=0.25))
    handlers[State.INVESTIGATE] = lambda run: Step(
        State.REPORT_READY, "written", Usage(hosted_api_usd=0.1, input_tokens=70, output_tokens=30)
    )
    end = run_with_fake_approvals(REQUEST, db, handlers, max_budget_usd=10)
    measured = db.measurements(end.run_id)
    assert measured.training.gpu_usd == 2.5
    assert measured.training.input_tokens == 9
    assert measured.training.elapsed_s >= 0.05
    assert measured.comparison.gpu_usd == 0.25
    assert measured.comparison.hosted_api_usd == 0.1
    assert measured.comparison.input_tokens == 70
    assert measured.comparison.output_tokens == 30
    assert measured.comparison.elapsed_s < measured.training.elapsed_s
    assert measured.total_usd == pytest.approx(2.85)


def test_a_retry_is_counted_and_both_attempts_are_paid_for(db: RunDatabase) -> None:
    attempts = []

    def flaky(run: RunContext) -> Step:
        attempts.append(1)
        next_state = State.TRAINING_FAILED if len(attempts) == 1 else State.AUDIT_RUN
        return Step(next_state, "attempt", Usage(gpu_usd=0.5))

    handlers = stub_handlers()
    handlers[State.TRAINING] = flaky
    handlers[State.TRAINING_FAILED] = lambda run: Step(State.TRAINING, "retry", Usage())
    end = run_request(REQUEST, db, handlers, max_budget_usd=10)
    measured = db.measurements(end.run_id)
    assert measured.training_retries == 1
    assert measured.training.gpu_usd == 1.0


def test_spend_on_a_refused_move_still_counts(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = lambda run: Step(State.AUDIT_RUN, "skip", Usage(gpu_usd=0.3))
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert db.measurements(end.run_id).comparison.gpu_usd == 0.3


def _watch_db(
    db: RunDatabase,
    run_ended: threading.Event,
    spend_saved: threading.Event,
) -> None:
    """Make db set run_ended once SUITE_CHECK's move to FAILED is saved, and
    spend_saved once PREFLIGHT's handler run is saved. Lets a test force the order."""
    real_move = db.record_transition
    real_spend = db.record_handler_run

    def record_transition(
        run_id: str,
        from_state: State,
        to_state: State,
        reason: str,
        outputs: dict[str, Any] | None = None,
    ) -> None:
        real_move(run_id, from_state, to_state, reason, outputs)
        if from_state is State.SUITE_CHECK and to_state is State.FAILED:
            run_ended.set()

    def record_handler_run(
        run_id: str,
        state: State,
        elapsed_s: float,
        usage: Usage | None,
        started_at: Any = None,
    ) -> None:
        real_spend(run_id, state, elapsed_s, usage, started_at=started_at)
        if state is State.PREFLIGHT:
            spend_saved.set()

    db.record_transition = record_transition  # type: ignore[method-assign]
    db.record_handler_run = record_handler_run  # type: ignore[method-assign]


def test_spend_saved_after_the_other_branch_ended_the_run_still_counts(db: RunDatabase) -> None:
    # Order forced: PREFLIGHT's handler is running when SUITE_CHECK ends the run,
    # and it only returns once the run has ended.
    preflight_running = threading.Event()
    run_ended = threading.Event()
    _watch_db(db, run_ended, threading.Event())

    def preflight(run: RunContext) -> Step:
        preflight_running.set()
        assert run_ended.wait(timeout=10)
        return Step(State.DATA, "checked", Usage(gpu_usd=0.4))

    def suite_check(run: RunContext) -> Step:
        assert preflight_running.wait(timeout=10)
        return Step(State.FAILED, "no workflow", Usage())

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = preflight
    handlers[State.SUITE_CHECK] = suite_check
    end = run_request(REQUEST, db, handlers)
    assert end.from_state is State.SUITE_CHECK
    assert db.measurements(end.run_id).comparison.gpu_usd == 0.4
    assert len(_handler_elapsed(db, State.PREFLIGHT)) == 1


def test_spend_saved_before_the_other_branch_ended_the_run_counts_once(db: RunDatabase) -> None:
    # Order forced: SUITE_CHECK ends the run only after PREFLIGHT's spend is saved.
    spend_saved = threading.Event()
    _watch_db(db, threading.Event(), spend_saved)

    def suite_check(run: RunContext) -> Step:
        assert spend_saved.wait(timeout=10)
        return Step(State.FAILED, "no workflow", Usage())

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = lambda run: Step(State.DATA, "checked", Usage(gpu_usd=0.4))
    handlers[State.SUITE_CHECK] = suite_check
    end = run_request(REQUEST, db, handlers)
    assert end.from_state is State.SUITE_CHECK
    assert db.measurements(end.run_id).comparison.gpu_usd == 0.4
    assert len(_handler_elapsed(db, State.PREFLIGHT)) == 1


def test_a_handler_that_never_ran_adds_no_spend(db: RunDatabase) -> None:
    # The third order, which a loaded machine can produce: the run ended before
    # PREFLIGHT's node started. Its handler must not run, so nothing is recorded.
    calls = []

    def preflight(run: RunContext) -> Step:
        calls.append(run.run_id)
        return Step(State.DATA, "checked", Usage(gpu_usd=0.4))

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = preflight
    run_id = db.create_run(REQUEST)
    db.fail_run(run_id, "cancelled")
    graph = build_graph(db, handlers)
    graph.invoke({"run_id": run_id, "request": REQUEST, "next": {}})
    assert calls == []
    assert db.measurements(run_id).comparison.gpu_usd == 0


# Unknown spend is never a zero


def test_a_crash_is_timed_and_marked_as_unknown_spend(db: RunDatabase) -> None:
    def crash(run: RunContext) -> Step:
        time.sleep(0.02)
        raise RuntimeError("GPU went away")

    handlers = stub_handlers()
    handlers[State.TRAINING] = crash
    end = run_request(REQUEST, db, handlers)
    measured = db.measurements(end.run_id)
    assert measured.unreported_usage == [State.TRAINING]
    assert measured.training.elapsed_s >= 0.02
    assert "unreported_usage=TRAINING" in measured.summary()


def test_no_usage_is_unknown_and_an_empty_usage_is_a_real_zero(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.DATA] = lambda run: Step(State.TRAINING, "unknown")
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "nothing spent", Usage())
    end = run_request(REQUEST, db, handlers)
    assert db.measurements(end.run_id).unreported_usage == [State.DATA]


@pytest.mark.parametrize(
    "usage",
    [
        Usage(gpu_usd=-1),
        Usage(hosted_api_usd=math.nan),
        Usage(gpu_usd=math.inf),
        Usage(gpu_usd=True),
        Usage(gpu_usd="1.0"),  # type: ignore[arg-type]
        Usage(input_tokens=-1),
        Usage(output_tokens=1.5),  # type: ignore[arg-type]
        Usage(output_tokens=True),
        Usage(input_tokens=2**63),
        {"gpu_usd": 1.0},
    ],
)
def test_a_bad_usage_fails_the_run_and_is_not_saved(
    db: RunDatabase,
    usage: object,
) -> None:
    handlers = stub_handlers()
    handlers[State.DATA] = lambda run: Step(State.TRAINING, "ok", usage)  # type: ignore[arg-type]
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert end.from_state is State.DATA
    assert "bad usage" in end.reason
    measured = db.measurements(end.run_id)
    assert measured.unreported_usage == [State.DATA]
    assert measured.total_usd == 0


# The budget ceiling


def test_a_zero_budget_ends_the_run_before_any_handler(db: RunDatabase) -> None:
    calls = []

    def request(run: RunContext) -> Step:
        calls.append(run.run_id)
        return Step(State.CONFIGURED, "ok", Usage())

    handlers = stub_handlers()
    handlers[State.REQUEST] = request
    end = run_request(REQUEST, db, handlers, max_budget_usd=0)
    assert end.to_state is State.FAILED
    assert end.from_state is State.REQUEST
    assert "max_budget_usd=0" in end.reason
    assert calls == []


def test_no_handler_starts_once_the_budget_is_reached(db: RunDatabase) -> None:
    calls = []

    def audit(run: RunContext) -> Step:
        calls.append(run.run_id)
        return Step(State.INVESTIGATE, "scored", Usage())

    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "done", Usage(gpu_usd=1.0))
    handlers[State.AUDIT_RUN] = audit
    end = run_with_fake_approvals(REQUEST, db, handlers, max_budget_usd=1.0)
    assert end.to_state is State.FAILED
    assert "hit the budget" in end.reason
    assert calls == []


def test_a_run_just_under_budget_finishes(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "done", Usage(gpu_usd=0.99))
    assert run_with_fake_approvals(REQUEST, db, handlers, max_budget_usd=1.0).to_state is State.DONE


def test_training_spend_counts_against_the_budget(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "done", Usage(gpu_usd=5))
    assert run_with_fake_approvals(REQUEST, db, handlers, max_budget_usd=1).to_state is State.FAILED


@pytest.mark.parametrize("budget", [-1, -0.01, math.nan, math.inf])
def test_a_bad_budget_is_refused_before_any_run(
    db: RunDatabase,
    budget: float,
) -> None:
    with pytest.raises(ValueError, match="max_budget_usd"):
        run_request(REQUEST, db, max_budget_usd=budget)
    with sqlite3.connect(db.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone() == (0,)


# The database API


@pytest.mark.parametrize("elapsed", [-1, math.nan, math.inf, True, "1"])
def test_record_handler_run_refuses_bad_elapsed_time(
    db: RunDatabase,
    elapsed: object,
) -> None:
    run_id = db.create_run(REQUEST)
    with pytest.raises(ValueError, match="elapsed_s"):
        db.record_handler_run(run_id, State.REQUEST, elapsed, Usage())  # type: ignore[arg-type]
    assert db.measurements(run_id).handler_runs == 0


def test_record_handler_run_refuses_bad_usage(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    with pytest.raises(ValueError, match="gpu_usd"):
        db.record_handler_run(run_id, State.REQUEST, 0.1, Usage(gpu_usd=-1))


def test_unknown_run_ids_are_refused(db: RunDatabase) -> None:
    with pytest.raises(RunNotFoundError):
        db.record_handler_run("nope", State.REQUEST, 0.1, Usage())
    with pytest.raises(RunNotFoundError):
        db.measurements("nope")


def test_measurements_of_a_run_that_is_still_going(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    db.record_handler_run(run_id, State.REQUEST, 0.1, Usage(hosted_api_usd=0.2))
    measured = db.measurements(run_id)
    # The handler row was saved after the only move, so the run's span covers it.
    assert measured.end_to_end_s >= 0
    assert measured.comparison.elapsed_s == 0.1
    assert db.spent_usd(run_id) == 0.2


def test_a_schema_1_file_gets_the_new_table_and_keeps_its_runs(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    run_id = RunDatabase(path).create_run(REQUEST)
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE heartbeats")
        conn.execute("DROP TABLE agent_calls")
        conn.execute("DROP TABLE decisions")
        conn.execute("DROP TABLE handler_runs")
        conn.execute("ALTER TABLE transitions DROP COLUMN outputs")
        conn.execute("PRAGMA user_version = 1")
    reopened = RunDatabase(path)
    assert reopened.measurements(run_id).handler_runs == 0
    assert reopened.active_states(run_id) == [State.REQUEST]


# Reaching the logs and the CLI


def test_every_run_logs_its_measurements(
    db: RunDatabase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        end = run_request(REQUEST, db)
    lines = [record.getMessage() for record in caplog.records]
    assert any(end.run_id in line and "end_to_end_s=" in line for line in lines)


def test_a_failed_run_logs_its_measurements_too(
    db: RunDatabase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        run_request(REQUEST, db, max_budget_usd=0)
    assert any("end_to_end_s=" in record.getMessage() for record in caplog.records)


def test_the_cli_budget_reaches_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = [
        "tunecheck",
        "--task",
        REQUEST,
        "--db",
        str(tmp_path / "runs.db"),
        "--max-budget-usd",
        "0",
    ]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit):
        cli.main()
    assert "hit the budget" in capsys.readouterr().out


def test_by_state_splits_the_handler_runs_and_adds_up_to_the_totals(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = lambda run: Step(State.DATA, "ok", Usage(hosted_api_usd=0.5))
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "ok", Usage(gpu_usd=0.25))
    end = run_request(REQUEST, db, handlers)
    measured = db.measurements(end.run_id)
    assert measured.by_state[State.PREFLIGHT].totals.hosted_api_usd == 0.5
    assert measured.by_state[State.TRAINING].totals.gpu_usd == 0.25
    assert State.CONFIGURED not in measured.by_state  # It has no handler runs.
    assert sum(s.handler_runs for s in measured.by_state.values()) == measured.handler_runs
    assert sum(s.totals.total_usd for s in measured.by_state.values()) == measured.total_usd
