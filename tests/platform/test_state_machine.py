"""The state machine, the run database, and the graph, through their public entry points.

Each test plays a run TuneCheck must handle: the happy path, each terminal
state, a handler that crashes or asks for an illegal move, the two branches
arriving at AUDIT_RUN in either order, and a run that never stops.
"""

from pathlib import Path

import pytest

from tunecheck.platform.database import (
    RunDatabase,
    RunFinishedError,
    RunNotFoundError,
)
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


@pytest.mark.parametrize(
    ("from_state", "to_state"),
    [(src, dst) for src, targets in LEGAL_TRANSITIONS.items() for dst in targets],
)
def test_every_legal_transition_is_accepted(
    from_state: State,
    to_state: State,
) -> None:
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
    with pytest.raises(ValueError, match="never entered"):
        db.record_transition(run_id, State.PREFLIGHT, State.DATA, "not there yet")


def test_database_refuses_empty_reason(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    with pytest.raises(ValueError, match="reason"):
        db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "   ")


def test_database_refuses_moves_after_the_run_ended(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    db.record_transition(run_id, State.REQUEST, State.REJECTED, "guardrail")
    with pytest.raises(RunFinishedError):
        db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "try again")


def test_database_unknown_run_id(db: RunDatabase) -> None:
    with pytest.raises(RunNotFoundError):
        db.transitions("no-such-run")
    with pytest.raises(RunNotFoundError):
        db.record_transition("no-such-run", State.REQUEST, State.CONFIGURED, "x")


def test_database_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    end = run_request(REQUEST, RunDatabase(path))
    reopened = RunDatabase(path)
    assert reopened.terminal_state(end.run_id) == end
    assert all(row.created_at for row in reopened.transitions(end.run_id))


# Whole runs through the graph


def test_stub_run_visits_every_happy_path_state_and_ends_done(db: RunDatabase) -> None:
    end = run_request(REQUEST, db)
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
    handlers[State.DATA] = _always(State.NEEDS_REVIEW, "license unclear")
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.DONE
    assert (State.NEEDS_REVIEW, State.TRAINING) in _moves(db, end.run_id)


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
    handlers[State.DATA] = _always(State.NEEDS_REVIEW, "license unclear")
    handlers[State.TRAINING] = flaky_training
    handlers[State.TRAINING_FAILED] = _always(State.TRAINING, "retry 1 of 1")
    end = run_request(REQUEST, db, handlers)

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
    end = run_request(REQUEST, db, handlers)
    moves = _moves(db, end.run_id)
    assert end.to_state is State.DONE
    assert audit_calls == [end.run_id]
    assert moves.index((State.TRAINING, State.AUDIT_RUN)) < moves.index(
        (State.SUITE_FROZEN, State.AUDIT_RUN)
    )
    assert moves.index((State.SUITE_FROZEN, State.AUDIT_RUN)) < moves.index(
        (State.AUDIT_RUN, State.INVESTIGATE)
    )


def test_eval_branch_failure_stops_the_training_branch(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.SUITE_CHECK] = _always(State.FAILED, "workflow config invalid")
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert _terminal_rows(db, end.run_id) == [State.FAILED]
    assert State.INVESTIGATE not in {to for _, to in _moves(db, end.run_id)}


def test_endless_retry_hits_step_limit_and_fails(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.TRAINING] = _always(State.TRAINING_FAILED, "out of memory")
    handlers[State.TRAINING_FAILED] = _always(State.TRAINING, "retry forever")
    end = run_request(REQUEST, db, handlers, max_steps=12)
    assert end.to_state is State.FAILED
    assert "max_steps=12" in end.reason
    assert _terminal_rows(db, end.run_id) == [State.FAILED]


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
    answer = run(REQUEST, max_iterations=50, db_path=path)
    run_id = answer.split()[1]
    assert "ended in DONE" in answer
    assert RunDatabase(path).terminal_state(run_id).to_state is State.DONE
