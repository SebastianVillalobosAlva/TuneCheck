"""The state machine, the run database, and the graph, through their public entry points.

Each test plays a run TuneCheck must handle: the happy path, each terminal
state, a handler that crashes or asks for an illegal move, the two branches
arriving at AUDIT_RUN in either order, and a run that never stops.
"""

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from tunecheck.platform.database import (
    RunDatabase,
    RunFinishedError,
    RunNotFoundError,
    Transition,
)
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.graph import run_request
from tunecheck.platform.handlers import RunContext, Step, stub_handlers
from tunecheck.platform.states import (
    LEGAL_TRANSITIONS,
    TERMINAL_STATES,
    IllegalTransitionError,
    State,
    check_transition,
)

REQUEST = "fine-tune Qwen3-8B on support tickets for customer_support_v1"

# Plan section 4, copied edge by edge from the diagram and the table, so a
# change to the transition table that the plan does not draw fails a test.
PLAN_EDGES: set[tuple[State, State]] = {
    (State.REQUEST, State.CONFIGURED),
    (State.REQUEST, State.REJECTED),
    (State.CONFIGURED, State.PREFLIGHT),
    (State.CONFIGURED, State.SUITE_CHECK),
    (State.PREFLIGHT, State.DATA),
    (State.PREFLIGHT, State.BLOCKED),
    (State.DATA, State.TRAINING),
    (State.DATA, State.NEEDS_REVIEW),
    (State.TRAINING, State.AUDIT_RUN),
    (State.TRAINING, State.TRAINING_FAILED),
    (State.TRAINING_FAILED, State.TRAINING),
    (State.TRAINING_FAILED, State.FAILED),
    (State.SUITE_CHECK, State.EVAL_DRAFT),
    (State.SUITE_CHECK, State.SUITE_FROZEN),  # a frozen suite already exists
    (State.EVAL_DRAFT, State.AWAITING_APPROVAL),
    (State.AWAITING_APPROVAL, State.SUITE_FROZEN),
    (State.SUITE_FROZEN, State.AUDIT_RUN),
    (State.AUDIT_RUN, State.INVESTIGATE),
    (State.INVESTIGATE, State.REPORT_READY),
    (State.REPORT_READY, State.DONE),
}

# Not drawn in the plan; agreed in the review of PR #14.
PROPOSED_EDGES: set[tuple[State, State]] = {
    (State.NEEDS_REVIEW, State.DATA),
    (State.NEEDS_REVIEW, State.BLOCKED),
    (State.TRAINING_FAILED, State.PREFLIGHT),
    (State.AWAITING_APPROVAL, State.BLOCKED),
}


def _flag_until_cleared(run: RunContext) -> Step:
    """A DATA handler that stops for a human, and goes on once one cleared the dataset."""
    if State.NEEDS_REVIEW in run.outputs:
        return Step(State.TRAINING, "cleared by a human")
    return Step(State.NEEDS_REVIEW, "license unclear")


def _human_clears(run: RunContext) -> Step:
    """A NEEDS_REVIEW handler where the human clears the dataset."""
    return Step(State.DATA, "license confirmed", outputs={"cleared": True})


def _always(
    next_state: State,
    reason: str = "scripted",
) -> object:
    """A handler that always answers with the same move."""
    return lambda run: Step(next_state, reason)


def _moves(
    db: RunDatabase,
    run_id: str,
) -> list[tuple[State | None, State]]:
    """The saved moves of a run, as (from, to) pairs."""
    return [(row.from_state, row.to_state) for row in db.transitions(run_id)]


def _terminal_rows(
    db: RunDatabase,
    run_id: str,
) -> list[State]:
    """Every terminal state the run entered. A correct run has exactly one."""
    return [row.to_state for row in db.transitions(run_id) if row.to_state in TERMINAL_STATES]


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


# The transition table


def test_transition_table_matches_the_plan() -> None:
    table = {(src, dst) for src, targets in LEGAL_TRANSITIONS.items() for dst in targets}
    to_failed = {(state, State.FAILED) for state in State if state not in TERMINAL_STATES}
    assert table == PLAN_EDGES | PROPOSED_EDGES | to_failed


@pytest.mark.parametrize(
    ("from_state", "to_state"),
    sorted(PLAN_EDGES | PROPOSED_EDGES),
)
def test_every_legal_transition_is_accepted(
    from_state: State,
    to_state: State,
) -> None:
    check_transition(from_state, to_state)


def test_every_move_the_plan_does_not_allow_raises() -> None:
    allowed = PLAN_EDGES | PROPOSED_EDGES
    for from_state in State:
        for to_state in State:
            if (from_state, to_state) in allowed:
                continue
            if to_state is State.FAILED and from_state not in TERMINAL_STATES:
                continue
            with pytest.raises(IllegalTransitionError):
                check_transition(from_state, to_state)


@pytest.mark.parametrize(
    ("from_state", "to_state"),
    [
        (State.CONFIGURED, State.DATA),  # skips PREFLIGHT
        (State.REQUEST, State.TRAINING),
        (State.PREFLIGHT, State.AUDIT_RUN),
        (State.EVAL_DRAFT, State.SUITE_FROZEN),  # skips human approval
        (State.REPORT_READY, State.REPORT_READY),
        (State.DONE, State.REQUEST),  # a terminal state never moves again
        (State.FAILED, State.FAILED),
    ],
)
def test_illegal_transition_raises(
    from_state: State,
    to_state: State,
) -> None:
    with pytest.raises(IllegalTransitionError):
        check_transition(from_state, to_state)


def test_every_state_is_reachable_and_every_non_terminal_can_fail() -> None:
    reachable = {State.REQUEST}
    for targets in LEGAL_TRANSITIONS.values():
        reachable |= targets
    assert reachable == set(State)
    assert all(State.FAILED in targets for targets in LEGAL_TRANSITIONS.values())
    assert TERMINAL_STATES.isdisjoint(LEGAL_TRANSITIONS)


# The run database


def test_database_refuses_illegal_move_and_saves_nothing(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    with pytest.raises(IllegalTransitionError):
        db.record_transition(run_id, State.REQUEST, State.DATA, "skip ahead")
    assert _moves(db, run_id) == [(None, State.REQUEST)]


def test_database_refuses_move_from_a_state_the_run_never_entered(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    with pytest.raises(ValueError, match="not in PREFLIGHT"):
        db.record_transition(run_id, State.PREFLIGHT, State.DATA, "not there yet")


def _to_suite_frozen(
    db: RunDatabase,
) -> str:
    """A run whose eval branch reached SUITE_FROZEN and training branch PREFLIGHT."""
    run_id = db.create_run(REQUEST)
    db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "ok")
    db.record_transition(run_id, State.CONFIGURED, State.PREFLIGHT, "training branch")
    db.record_transition(run_id, State.CONFIGURED, State.SUITE_CHECK, "eval branch")
    db.record_transition(run_id, State.SUITE_CHECK, State.SUITE_FROZEN, "suite exists")
    return run_id


# Each move is legal in the table, but not from where the run is now. The
# database must refuse it even when code calls it directly, skipping the graph.
@pytest.mark.parametrize(
    ("setup", "bad_move", "message"),
    [
        # A drafted suite frozen with no human approval (hard rule 3).
        (
            [(State.SUITE_CHECK, State.EVAL_DRAFT)],
            (State.SUITE_CHECK, State.SUITE_FROZEN),
            "not in SUITE_CHECK",
        ),
        # The dataset review skipped.
        (
            [(State.PREFLIGHT, State.DATA), (State.DATA, State.NEEDS_REVIEW)],
            (State.DATA, State.TRAINING),
            "not in DATA",
        ),
        # The run started again after it moved on.
        ([], (State.REQUEST, State.CONFIGURED), "not in REQUEST"),
        # A third branch after both have started.
        ([], (State.CONFIGURED, State.PREFLIGHT), "not in CONFIGURED"),
    ],
)
def test_database_refuses_skips_and_replays(
    db: RunDatabase,
    setup: list[tuple[State, State]],
    bad_move: tuple[State, State],
    message: str,
) -> None:
    run_id = db.create_run(REQUEST)
    db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "ok")
    db.record_transition(run_id, State.CONFIGURED, State.PREFLIGHT, "training branch")
    db.record_transition(run_id, State.CONFIGURED, State.SUITE_CHECK, "eval branch")
    for from_state, to_state in setup:
        db.record_transition(run_id, from_state, to_state, "setup")
    before = _moves(db, run_id)
    with pytest.raises(ValueError, match=message):
        db.record_transition(run_id, *bad_move, "bad")
    assert _moves(db, run_id) == before


def test_database_refuses_starting_one_branch_twice(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "ok")
    db.record_transition(run_id, State.CONFIGURED, State.PREFLIGHT, "training branch")
    with pytest.raises(ValueError, match="already started the PREFLIGHT branch"):
        db.record_transition(run_id, State.CONFIGURED, State.PREFLIGHT, "training again")
    db.record_transition(run_id, State.CONFIGURED, State.SUITE_CHECK, "eval branch")
    assert set(db.active_states(run_id)) == {State.PREFLIGHT, State.SUITE_CHECK}


def test_database_audit_starts_only_after_both_branches_arrive(db: RunDatabase) -> None:
    run_id = _to_suite_frozen(db)
    db.record_transition(run_id, State.SUITE_FROZEN, State.AUDIT_RUN, "suite ready")
    with pytest.raises(ValueError, match="both branches"):
        db.record_transition(run_id, State.AUDIT_RUN, State.INVESTIGATE, "no adapter yet")

    db.record_transition(run_id, State.PREFLIGHT, State.DATA, "ok")
    db.record_transition(run_id, State.DATA, State.TRAINING, "ok")
    db.record_transition(run_id, State.TRAINING, State.AUDIT_RUN, "adapter ready")
    db.record_transition(run_id, State.AUDIT_RUN, State.INVESTIGATE, "scored")
    with pytest.raises(ValueError, match="not in AUDIT_RUN"):
        db.record_transition(run_id, State.AUDIT_RUN, State.INVESTIGATE, "scored again")
    assert db.active_states(run_id) == [State.INVESTIGATE]


def test_database_a_half_joined_run_can_still_fail(db: RunDatabase) -> None:
    run_id = _to_suite_frozen(db)
    db.record_transition(run_id, State.SUITE_FROZEN, State.AUDIT_RUN, "suite ready")
    assert set(db.active_states(run_id)) == {State.AUDIT_RUN, State.PREFLIGHT}
    db.record_transition(run_id, State.AUDIT_RUN, State.FAILED, "stopped by developer")
    assert db.active_states(run_id) == []


def test_database_refuses_empty_reason(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    with pytest.raises(ValueError, match="reason"):
        db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "   ")


def test_database_refuses_moves_after_the_run_ended(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    db.record_transition(run_id, State.REQUEST, State.REJECTED, "guardrail")
    with pytest.raises(RunFinishedError):
        db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "try again")


def test_database_schema_refuses_a_second_terminal_row(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    db.record_transition(run_id, State.REQUEST, State.REJECTED, "guardrail")
    with sqlite3.connect(db.path) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO transitions (run_id, from_state, to_state, reason, created_at)"
            " VALUES (?, 'REQUEST', 'FAILED', 'raw write', 'now')",
            (run_id,),
        )


def test_two_database_objects_racing_to_end_a_run_end_it_once(tmp_path: Path) -> None:
    # Like the CLI and the web service: two objects, one file, no shared lock.
    path = tmp_path / "runs.db"
    first, second = RunDatabase(path), RunDatabase(path)
    run_id = first.create_run(REQUEST)
    barrier = threading.Barrier(8)
    outcomes: list[str] = []

    def end_run(db: RunDatabase) -> None:
        barrier.wait()
        try:
            db.record_transition(run_id, State.REQUEST, State.REJECTED, "guardrail")
            outcomes.append("saved")
        except RunFinishedError:
            outcomes.append("refused")

    threads = [threading.Thread(target=end_run, args=(db,)) for db in [first, second] * 4]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["refused"] * 7 + ["saved"]
    assert _terminal_rows(first, run_id) == [State.REJECTED]


def test_a_locked_database_reports_the_lock_and_saves_nothing(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db", lock_timeout_s=0.1)
    run_id = db.create_run(REQUEST)
    other_writer = sqlite3.connect(db.path, isolation_level=None)
    other_writer.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "ok")
    finally:
        other_writer.execute("ROLLBACK")
        other_writer.close()
    assert _moves(db, run_id) == [(None, State.REQUEST)]


def test_an_error_that_ends_the_transaction_is_reported_as_itself(db: RunDatabase) -> None:
    # A trigger that rolls back behaves like a full disk: SQLite ends the
    # transaction itself, so the real error must not be hidden by a ROLLBACK.
    run_id = db.create_run(REQUEST)
    with sqlite3.connect(db.path) as conn:
        conn.execute(
            "CREATE TRIGGER refuse BEFORE INSERT ON transitions "
            "BEGIN SELECT RAISE(ROLLBACK, 'write refused'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="write refused"):
        db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "go")


def test_database_unknown_run_id(db: RunDatabase) -> None:
    with pytest.raises(RunNotFoundError):
        db.transitions("no-such-run")
    with pytest.raises(RunNotFoundError):
        db.record_transition("no-such-run", State.REQUEST, State.CONFIGURED, "x")


def test_database_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    end = run_with_fake_approvals(REQUEST, RunDatabase(path))
    reopened = RunDatabase(path)
    assert reopened.terminal_state(end.run_id) == end
    assert all(row.created_at for row in reopened.transitions(end.run_id))


# Whole runs through the graph


def test_stub_run_visits_every_happy_path_state_and_ends_done(db: RunDatabase) -> None:
    end = run_with_fake_approvals(REQUEST, db)
    assert end.to_state is State.DONE
    visited = {to for _, to in _moves(db, end.run_id)}
    assert visited == set(State) - {
        State.NEEDS_REVIEW,
        State.TRAINING_FAILED,
        State.REJECTED,
        State.BLOCKED,
        State.FAILED,
    }
    assert _terminal_rows(db, end.run_id) == [State.DONE]
    assert all(row.reason for row in db.transitions(end.run_id))


@pytest.mark.parametrize(
    ("state", "next_state", "terminal"),
    [
        (State.REQUEST, State.REJECTED, State.REJECTED),
        (State.PREFLIGHT, State.BLOCKED, State.BLOCKED),
        (State.TRAINING, State.TRAINING_FAILED, State.FAILED),
        (State.EVAL_DRAFT, State.FAILED, State.FAILED),
    ],
)
def test_each_terminal_state_is_reached_once_with_its_reason(
    db: RunDatabase,
    state: State,
    next_state: State,
    terminal: State,
) -> None:
    handlers = stub_handlers()
    handlers[state] = _always(next_state, "scripted stop")
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is terminal
    assert end.reason
    assert _terminal_rows(db, end.run_id) == [terminal]
    assert (State.AUDIT_RUN, State.INVESTIGATE) not in _moves(db, end.run_id)


def test_needs_review_then_human_clears_dataset(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.DATA] = _flag_until_cleared
    handlers[State.NEEDS_REVIEW] = _human_clears
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE
    moves = _moves(db, end.run_id)
    assert (State.NEEDS_REVIEW, State.DATA) in moves
    assert moves.count((State.DATA, State.NEEDS_REVIEW)) == 1


def test_handler_that_crashes_ends_run_failed_with_reason(db: RunDatabase) -> None:
    def crash(run: RunContext) -> Step:
        raise RuntimeError("GPU went away")

    handlers = stub_handlers()
    handlers[State.TRAINING] = crash
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert end.from_state is State.TRAINING
    assert "GPU went away" in end.reason


@pytest.mark.parametrize(
    "bad_answer",
    [
        Step(State.TRAINING, "skip preflight"),  # illegal from PREFLIGHT
        Step(State.DATA, ""),  # no reason
        Step("NOT_A_STATE", "typo"),  # type: ignore[arg-type]
        "DATA",  # not a Step at all
        None,
    ],
)
def test_preflight_handler_cannot_skip_or_misbehave(
    db: RunDatabase,
    bad_answer: object,
) -> None:
    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = lambda run: bad_answer
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert end.from_state is State.PREFLIGHT
    moves = _moves(db, end.run_id)
    assert (State.PREFLIGHT, State.TRAINING) not in moves
    assert (State.PREFLIGHT, State.DATA) not in moves
    assert _terminal_rows(db, end.run_id) == [State.FAILED]


def test_frozen_suite_arrives_first_and_audit_waits_for_retried_training(
    db: RunDatabase,
) -> None:
    attempts = []

    def flaky_training(run: RunContext) -> Step:
        attempts.append(run.run_id)
        if len(attempts) == 1:
            return Step(State.TRAINING_FAILED, "out of memory")
        return Step(State.AUDIT_RUN, "adapter ready")

    handlers = stub_handlers()
    handlers[State.SUITE_CHECK] = _always(State.SUITE_FROZEN, "frozen suite exists")
    handlers[State.DATA] = _flag_until_cleared
    handlers[State.NEEDS_REVIEW] = _human_clears
    handlers[State.TRAINING] = flaky_training
    handlers[State.TRAINING_FAILED] = _always(State.TRAINING, "retry 1 of 1")
    end = run_with_fake_approvals(REQUEST, db, handlers)

    moves = _moves(db, end.run_id)
    assert end.to_state is State.DONE
    assert len(attempts) == 2
    audit_start = moves.index((State.AUDIT_RUN, State.INVESTIGATE))
    assert moves.index((State.SUITE_FROZEN, State.AUDIT_RUN)) < audit_start
    assert moves.index((State.TRAINING, State.AUDIT_RUN)) < audit_start
    assert moves.count((State.AUDIT_RUN, State.INVESTIGATE)) == 1


def test_adapter_arrives_first_and_audit_waits_for_suite(db: RunDatabase) -> None:
    audit_calls = []

    def audit(run: RunContext) -> Step:
        audit_calls.append(run.run_id)
        return Step(State.INVESTIGATE, "scored")

    handlers = stub_handlers()
    handlers[State.AUDIT_RUN] = audit
    # With the stubs, the training branch (3 states) reaches AUDIT_RUN one step
    # before the eval branch (4 states), so the first arrival must wait.
    end = run_with_fake_approvals(REQUEST, db, handlers)
    moves = _moves(db, end.run_id)
    assert end.to_state is State.DONE
    assert audit_calls == [end.run_id]
    assert moves.index((State.TRAINING, State.AUDIT_RUN)) < moves.index(
        (State.SUITE_FROZEN, State.AUDIT_RUN)
    )
    assert moves.index((State.SUITE_FROZEN, State.AUDIT_RUN)) < moves.index(
        (State.AUDIT_RUN, State.INVESTIGATE)
    )


class _SlowReads(RunDatabase):
    """A database whose reads are slow, like a busy disk or a preempted thread."""

    def transitions(
        self,
        run_id: str,
    ) -> list[Transition]:
        time.sleep(0.05)
        return super().transitions(run_id)


def test_audit_runs_once_when_the_suite_is_frozen_alongside_the_first_arrival(
    tmp_path: Path,
) -> None:
    # The stubs put the first AUDIT_RUN trigger and SUITE_FROZEN in the same
    # LangGraph step. Slow reads let SUITE_FROZEN save before AUDIT_RUN looks,
    # which made the old "is everyone here?" check run the audit twice.
    db = _SlowReads(tmp_path / "runs.db")
    audit_calls = []

    def audit(run: RunContext) -> Step:
        audit_calls.append(run.run_id)
        return Step(State.INVESTIGATE, "scored")

    handlers = stub_handlers()
    handlers[State.AUDIT_RUN] = audit
    end = run_with_fake_approvals(REQUEST, db, handlers)
    moves = _moves(db, end.run_id)
    assert end.to_state is State.DONE
    assert audit_calls == [end.run_id]
    assert moves.count((State.AUDIT_RUN, State.INVESTIGATE)) == 1
    assert moves.count((State.INVESTIGATE, State.REPORT_READY)) == 1


def test_eval_branch_failure_stops_the_training_branch(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.SUITE_CHECK] = _always(State.FAILED, "workflow config invalid")
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert _terminal_rows(db, end.run_id) == [State.FAILED]
    assert State.INVESTIGATE not in {to for _, to in _moves(db, end.run_id)}


def test_a_handler_never_starts_after_the_other_branch_ended_the_run(
    db: RunDatabase,
) -> None:
    # The terminal check at the start of each node: without it, a real TRAINING
    # handler would start a paid GPU job for a run that already failed.
    calls = []

    def suite_check(run: RunContext) -> Step:
        time.sleep(0.2)  # Let PREFLIGHT save its move to DATA first.
        return Step(State.FAILED, "no suite")

    def data(run: RunContext) -> Step:
        calls.append(run.run_id)
        return Step(State.TRAINING, "ok")

    handlers = stub_handlers()
    handlers[State.SUITE_CHECK] = suite_check
    handlers[State.DATA] = data
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert calls == []


def test_a_database_error_in_one_branch_still_ends_the_run(db: RunDatabase) -> None:
    real = db.record_transition

    def locked_for_preflight(
        run_id: str,
        from_state: State,
        to_state: State,
        reason: str,
        outputs: dict | None = None,
    ) -> None:
        if from_state is State.PREFLIGHT:
            raise sqlite3.OperationalError("database is locked")
        real(run_id, from_state, to_state, reason)

    db.record_transition = locked_for_preflight  # type: ignore[method-assign]
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        run_request(REQUEST, db)
    with sqlite3.connect(db.path) as conn:
        [(run_id,)] = conn.execute("SELECT run_id FROM runs").fetchall()
    end = db.terminal_state(run_id)
    # Which state it fails from is fixed in the next PR (fail_run); not pinned here.
    assert end.to_state is State.FAILED
    assert "platform error" in end.reason


def test_endless_retry_hits_step_limit_and_fails(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.TRAINING] = _always(State.TRAINING_FAILED, "out of memory")
    handlers[State.TRAINING_FAILED] = _always(State.TRAINING, "retry forever")
    end = run_request(REQUEST, db, handlers, max_steps=12)
    assert end.to_state is State.FAILED
    assert "max_steps=12" in end.reason
    assert _terminal_rows(db, end.run_id) == [State.FAILED]


@pytest.mark.parametrize("max_steps", range(1, 12))
def test_step_limit_at_any_point_fails_from_a_state_the_run_is_in(
    db: RunDatabase,
    max_steps: int,
) -> None:
    # The database refuses a FAILED row from a state the run is not in, so this
    # would raise if the limit were blamed on the wrong branch.
    end = run_request(REQUEST, db, max_steps=max_steps)
    # A run that gets far enough stops at the suite approval instead of ending.
    assert end.to_state in {State.FAILED, State.AWAITING_APPROVAL}
    if end.to_state is State.AWAITING_APPROVAL:
        assert _terminal_rows(db, end.run_id) == []
    else:
        assert _terminal_rows(db, end.run_id) == [end.to_state]
    if end.to_state is State.FAILED:
        assert f"max_steps={max_steps}" in end.reason


@pytest.mark.parametrize("max_steps", [0, -1])
def test_max_steps_below_one_is_refused(
    db: RunDatabase,
    max_steps: int,
) -> None:
    with pytest.raises(ValueError, match="max_steps"):
        run_request(REQUEST, db, max_steps=max_steps)


def test_missing_or_extra_handlers_are_refused_before_any_run(db: RunDatabase) -> None:
    missing = stub_handlers()
    del missing[State.PREFLIGHT]
    with pytest.raises(ValueError, match="PREFLIGHT"):
        run_request(REQUEST, db, missing)

    extra = stub_handlers()
    extra[State.DONE] = _always(State.DONE)
    with pytest.raises(ValueError, match="DONE"):
        run_request(REQUEST, db, extra)

    not_callable = stub_handlers()
    not_callable[State.DATA] = "DATA"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="DATA"):
        run_request(REQUEST, db, not_callable)


def test_stub_handlers_are_independent_copies() -> None:
    first = stub_handlers()
    first[State.PREFLIGHT] = _always(State.BLOCKED)
    second = stub_handlers()
    assert second[State.PREFLIGHT](RunContext("r", REQUEST)).next_state is State.DATA


def test_main_run_saves_a_finished_run(tmp_path: Path) -> None:
    from tunecheck.main import run

    path = tmp_path / "runs.db"
    end = run(REQUEST, max_iterations=50, db_path=path, fake_approvals=True)
    assert end.to_state is State.DONE
    assert RunDatabase(path).terminal_state(end.run_id) == end
