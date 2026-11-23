"""The error paths around a run: who gets blamed, and what survives old files.

Each test plays something that goes wrong outside a handler: a database error in
one branch, a cancel while branches start, two writers failing a run at once, a
run saved under an older state machine, and a database file from other code.
"""

import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from types import MappingProxyType

import pytest

from tunecheck import main as cli
from tunecheck.platform import database
from tunecheck.platform.database import (
    MoveRefusedError,
    RunDatabase,
    RunFinishedError,
    RunNotFoundError,
    RunVersionError,
    SchemaVersionError,
)
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.graph import run_request
from tunecheck.platform.handlers import RunContext, Step, stub_handlers
from tunecheck.platform.states import (
    LEGAL_TRANSITIONS,
    STATE_MACHINE_VERSION,
    TERMINAL_STATES,
    State,
)

REQUEST = "fine-tune Qwen3-8B on support tickets for customer_support_v1"


def _at_configured(db: RunDatabase) -> str:
    """A new run that has just reached CONFIGURED."""
    run_id = db.create_run(REQUEST)
    db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "configured")
    return run_id


def _only_run(db: RunDatabase) -> str:
    """The id of the single run in the database."""
    with sqlite3.connect(db.path) as conn:
        [(run_id,)] = conn.execute("SELECT run_id FROM runs").fetchall()
    return run_id


def _user_version(path: Path) -> int:
    with sqlite3.connect(path) as conn:
        return conn.execute("PRAGMA user_version").fetchone()[0]


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


# Who gets blamed


@pytest.mark.parametrize(
    "failing_state",
    [State.PREFLIGHT, State.DATA, State.SUITE_CHECK, State.EVAL_DRAFT],
)
def test_a_platform_error_is_blamed_on_the_branch_it_happened_in(
    db: RunDatabase,
    failing_state: State,
) -> None:
    real = db.record_transition

    def locked(
        run_id: str,
        from_state: State,
        to_state: State,
        reason: str,
        outputs: dict | None = None,
    ) -> None:
        if from_state == failing_state:
            raise sqlite3.OperationalError("database is locked")
        real(run_id, from_state, to_state, reason, outputs)

    db.record_transition = locked
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        run_request(REQUEST, db)
    end = db.terminal_state(_only_run(db))
    assert end.from_state == failing_state
    assert end.to_state == State.FAILED
    assert end.reason == "platform error OperationalError: database is locked"


def test_a_platform_error_is_not_called_a_refused_move(db: RunDatabase) -> None:
    real = db.record_transition

    def full(
        run_id: str,
        from_state: State,
        to_state: State,
        reason: str,
        outputs: dict | None = None,
    ) -> None:
        if from_state == State.DATA:
            raise sqlite3.OperationalError("database or disk is full")
        real(run_id, from_state, to_state, reason, outputs)

    db.record_transition = full
    with pytest.raises(sqlite3.OperationalError):
        run_request(REQUEST, db)
    assert "refused move" not in db.terminal_state(_only_run(db)).reason


def test_when_the_failure_cannot_be_saved_the_real_error_still_surfaces(
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def down(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("database is down")

    def cannot_save_failure(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("second error, while saving the failure")

    monkeypatch.setattr(db, "record_transition", down)
    monkeypatch.setattr(db, "fail_run", cannot_save_failure)
    with pytest.raises(sqlite3.OperationalError, match="database is down"):
        run_request(REQUEST, db)


@pytest.mark.parametrize(
    ("bad_step", "words"),
    [
        (Step(["DATA"], "a list"), "chose a list"),  # type: ignore[arg-type]
        (Step(State.DATA, None), "needs a reason"),  # type: ignore[arg-type]
        (Step(State.DATA, 7), "needs a reason"),  # type: ignore[arg-type]
    ],
)
def test_a_handler_with_wrong_field_types_fails_the_run_from_its_own_state(
    db: RunDatabase,
    bad_step: Step,
    words: str,
) -> None:
    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = lambda run: bad_step
    end = run_request(REQUEST, db, handlers)
    assert end.from_state is State.PREFLIGHT
    assert end.to_state is State.FAILED
    assert words in end.reason


def test_a_plain_string_state_behaves_like_the_state(db: RunDatabase) -> None:
    run_id = _at_configured(db)
    db.start_branches(run_id)
    db.record_transition(run_id, "PREFLIGHT", "FAILED", "stop")  # type: ignore[arg-type]
    end = db.terminal_state(run_id)
    assert end.from_state is State.PREFLIGHT
    assert end.to_state is State.FAILED


def test_a_plain_string_failed_can_leave_the_join_with_one_branch(db: RunDatabase) -> None:
    run_id = _at_configured(db)
    db.start_branches(run_id)
    db.record_transition(run_id, State.PREFLIGHT, State.DATA, "ok")
    db.record_transition(run_id, State.DATA, State.TRAINING, "ok")
    db.record_transition(run_id, State.TRAINING, State.AUDIT_RUN, "adapter ready")
    db.record_transition(run_id, State.AUDIT_RUN, "FAILED", "stop")  # type: ignore[arg-type]
    assert db.terminal_state(run_id).from_state is State.AUDIT_RUN


# Starting the branches


def test_a_cancel_while_branches_start_ends_the_run_cleanly(
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = db.start_branches
    started = []

    def cancelled_first(run_id: str) -> None:
        db.fail_run(run_id, "cancelled by the developer")
        started.append(run_id)
        real(run_id)

    monkeypatch.setattr(db, "start_branches", cancelled_first)
    end = run_request(REQUEST, db)
    assert started == [end.run_id]
    assert end.to_state is State.FAILED
    assert end.reason == "cancelled by the developer"
    assert State.PREFLIGHT not in {row.to_state for row in db.transitions(end.run_id)}


def test_start_branches_saves_both_moves_or_neither(db: RunDatabase) -> None:
    run_id = _at_configured(db)
    with sqlite3.connect(db.path) as conn:
        conn.execute(
            "CREATE TRIGGER refuse BEFORE INSERT ON transitions WHEN NEW.to_state = 'SUITE_CHECK' "
            "BEGIN SELECT RAISE(ABORT, 'write refused'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="write refused"):
        db.start_branches(run_id)
    assert db.active_states(run_id) == [State.CONFIGURED]


def test_start_branches_refuses_a_second_start_and_a_run_not_configured(
    db: RunDatabase,
) -> None:
    run_id = _at_configured(db)
    db.start_branches(run_id)
    with pytest.raises(MoveRefusedError):
        db.start_branches(run_id)
    with pytest.raises(MoveRefusedError, match="not in CONFIGURED"):
        db.start_branches(db.create_run(REQUEST))


# Failing a run


def test_fail_run_fails_from_the_named_state(db: RunDatabase) -> None:
    run_id = _at_configured(db)
    db.start_branches(run_id)
    end = db.fail_run(run_id, "gone", from_state=State.PREFLIGHT)
    assert end.from_state is State.PREFLIGHT
    assert db.terminal_state(run_id) == end


def test_fail_run_uses_the_newest_state_when_the_named_one_is_not_active(
    db: RunDatabase,
) -> None:
    run_id = _at_configured(db)
    db.start_branches(run_id)
    end = db.fail_run(run_id, "gone", from_state=State.TRAINING)
    assert end.from_state is State.SUITE_CHECK


def test_fail_run_does_nothing_once_the_run_ended(db: RunDatabase) -> None:
    end = run_with_fake_approvals(REQUEST, db)
    before = db.transitions(end.run_id)
    assert db.fail_run(end.run_id, "too late") is None
    assert db.transitions(end.run_id) == before


def test_fail_run_refuses_an_empty_reason(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    with pytest.raises(MoveRefusedError):
        db.fail_run(run_id, "  ")
    assert db.terminal_state(run_id) is None


def test_two_writers_failing_at_once_end_the_run_exactly_once(db: RunDatabase) -> None:
    run_id = _at_configured(db)
    db.start_branches(run_id)
    gate = threading.Barrier(8)
    results = []

    def writer(number: int) -> None:
        gate.wait()
        results.append(db.fail_run(run_id, f"writer {number}"))

    threads = [threading.Thread(target=writer, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(result is not None for result in results) == 1
    terminal = [row for row in db.transitions(run_id) if row.to_state in TERMINAL_STATES]
    assert len(terminal) == 1


def test_a_cancel_from_another_writer_mid_run_keeps_the_cancel_reason(
    db: RunDatabase,
) -> None:
    def cancel(run: RunContext) -> Step:
        db.fail_run(run.run_id, "cancelled by the developer")
        return Step(State.AUDIT_RUN, "adapter ready")

    handlers = stub_handlers()
    handlers[State.TRAINING] = cancel
    end = run_request(REQUEST, db, handlers)
    assert end.reason == "cancelled by the developer"
    assert State.INVESTIGATE not in {row.to_state for row in db.transitions(end.run_id)}


# Versions and schema


def test_each_run_saves_the_real_state_machine_version_and_real_times(
    db: RunDatabase,
) -> None:
    end = run_request(REQUEST, db)
    with sqlite3.connect(db.path) as conn:
        [(version,)] = conn.execute("SELECT state_machine_version FROM runs").fetchall()
    assert version == STATE_MACHINE_VERSION
    times = [datetime.fromisoformat(row.created_at) for row in db.transitions(end.run_id)]
    assert times == sorted(times)
    assert times[-1] > times[0]


@pytest.mark.parametrize("method", ["record", "start"])
def test_a_run_from_another_state_machine_version_cannot_move(
    db: RunDatabase,
    method: str,
) -> None:
    run_id = _at_configured(db)
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE runs SET state_machine_version = 'old'")
    before = db.transitions(run_id)
    with pytest.raises(RunVersionError, match="old"):
        if method == "record":
            db.record_transition(run_id, State.CONFIGURED, State.PREFLIGHT, "go")
        else:
            db.start_branches(run_id)
    assert db.transitions(run_id) == before


def test_a_run_from_another_state_machine_version_can_still_be_failed(db: RunDatabase) -> None:
    # FAILED is legal from every state in every version, so an unfinished run an
    # older version left behind can still end in exactly one terminal state.
    run_id = _at_configured(db)
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE runs SET state_machine_version = 'old'")
    end = db.fail_run(run_id, "superseded by state machine 2")
    assert (end.from_state, end.to_state) == (State.CONFIGURED, State.FAILED)
    assert db.terminal_state(run_id) == end
    assert db.fail_run(run_id, "again") is None  # Ends once only.


def test_failing_a_run_that_does_not_exist_is_refused(db: RunDatabase) -> None:
    with pytest.raises(RunNotFoundError):
        db.fail_run("no-such-run", "gone")


def test_a_new_file_is_at_the_latest_schema(db: RunDatabase) -> None:
    assert _user_version(db.path) == len(database._MIGRATIONS)


def test_a_file_from_before_versioning_keeps_its_runs(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    with sqlite3.connect(path) as conn:
        for statement in database._MIGRATIONS[0]:
            conn.execute(statement)
        conn.execute("PRAGMA user_version = 0")
        conn.execute("INSERT INTO runs VALUES ('r1', 'old', ?, 't')", (STATE_MACHINE_VERSION,))
        conn.execute(
            "INSERT INTO transitions (run_id, from_state, to_state, reason, created_at)"
            " VALUES ('r1', NULL, 'REQUEST', 'run created', 't')"
        )
    reopened = RunDatabase(path)
    assert _user_version(path) == len(database._MIGRATIONS)
    assert reopened.active_states("r1") == [State.REQUEST]


def test_a_new_migration_runs_once_on_an_existing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "runs.db"
    run_id = RunDatabase(path).create_run(REQUEST)
    added = [*database._MIGRATIONS, ["ALTER TABLE runs ADD COLUMN note TEXT"]]
    monkeypatch.setattr(database, "_MIGRATIONS", added)

    reopened = RunDatabase(path)  # A second ALTER TABLE would raise.
    RunDatabase(path)
    assert _user_version(path) == len(added)
    assert reopened.active_states(run_id) == [State.REQUEST]
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT note FROM runs").fetchall() == [(None,)]


def test_a_failed_migration_changes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "runs.db"
    RunDatabase(path)
    before = _user_version(path)
    added = [
        *database._MIGRATIONS,
        ["ALTER TABLE runs ADD COLUMN note TEXT", "NOT VALID SQL"],
    ]
    monkeypatch.setattr(database, "_MIGRATIONS", added)
    with pytest.raises(sqlite3.OperationalError):
        RunDatabase(path)
    assert _user_version(path) == before
    with sqlite3.connect(path) as conn:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(runs)")]
    assert "note" not in columns


def test_a_file_from_newer_code_is_refused_and_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    RunDatabase(path)
    future = len(database._MIGRATIONS) + 1
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {future}")
    with pytest.raises(SchemaVersionError):
        RunDatabase(path)
    assert _user_version(path) == future


@pytest.mark.parametrize("terminal", sorted(TERMINAL_STATES))
def test_the_one_terminal_index_covers_every_terminal_state(
    db: RunDatabase,
    terminal: State,
) -> None:
    run_id = db.create_run(REQUEST)
    insert = (
        "INSERT INTO transitions (run_id, from_state, to_state, reason, created_at)"
        " VALUES (?, 'REQUEST', ?, 'x', 't')"
    )
    with sqlite3.connect(db.path) as conn:
        conn.execute(insert, (run_id, terminal))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(insert, (run_id, terminal))


def test_the_terminal_index_lets_ordinary_states_repeat(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    insert = (
        "INSERT INTO transitions (run_id, from_state, to_state, reason, created_at)"
        " VALUES (?, 'TRAINING_FAILED', 'TRAINING', 'retry', 't')"
    )
    with sqlite3.connect(db.path) as conn:
        conn.execute(insert, (run_id,))
        conn.execute(insert, (run_id,))


# Small items


def test_the_transition_table_cannot_be_changed_at_runtime() -> None:
    assert isinstance(LEGAL_TRANSITIONS, MappingProxyType)
    with pytest.raises(TypeError):
        LEGAL_TRANSITIONS[State.REQUEST] = frozenset({State.DONE})  # type: ignore[index]


def test_a_reason_cannot_forge_a_log_line(
    db: RunDatabase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    handlers = stub_handlers()
    handlers[State.REQUEST] = lambda run: Step(State.REJECTED, "no\n2026 FAKE LINE")
    with caplog.at_level(logging.INFO):
        end = run_request(REQUEST, db, handlers)
    assert end.reason == "no\n2026 FAKE LINE"
    assert all("\n" not in record.getMessage() for record in caplog.records)


def test_the_finished_error_still_stops_a_late_move(db: RunDatabase) -> None:
    end = run_with_fake_approvals(REQUEST, db)
    with pytest.raises(RunFinishedError):
        db.record_transition(end.run_id, State.REPORT_READY, State.DONE, "again")


def test_cli_exits_zero_when_the_run_waits_for_a_person(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["tunecheck", "--task", REQUEST, "--db", str(tmp_path / "runs.db")]
    monkeypatch.setattr("sys.argv", argv)
    cli.main()
    assert "waiting in AWAITING_APPROVAL" in capsys.readouterr().out


def test_cli_exits_non_zero_when_the_run_does_not_finish(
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
        "--max-iterations",
        "3",
    ]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 1
    assert "ended in FAILED" in capsys.readouterr().out


def test_the_default_database_does_not_depend_on_the_working_directory() -> None:
    assert cli.DB_PATH.is_absolute()
    assert (cli.DB_PATH.parents[1] / "pyproject.toml").exists()
