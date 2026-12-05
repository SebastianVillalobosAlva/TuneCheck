"""Time spent waiting for a person is kept out of the latency number (issue #134).

end_to_end_s runs from a run's first move to its last, so a suite that waits a
night for approval would read as a night of latency. person_wait_s takes out the
stretches when every branch waited for a person, and machine_s is what is left.
Each rule is checked from both sides: waiting that must count, and machine work
that must not.
"""

import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tunecheck.platform.cost_report import (
    COST_REPORT_VERSION,
    SPEND_MEANING,
    build_cost_report,
    format_cost_report,
)
from tunecheck.platform.database import RunDatabase, Transition, Usage, person_wait_s
from tunecheck.platform.graph import resume_run, run_request
from tunecheck.platform.handlers import Handler, RunContext, Step, stub_handlers
from tunecheck.platform.states import State

REQUEST = "fine-tune Qwen3-8B on support tickets for customer_support_v1"
START = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def _moves(
    *steps: tuple[float, State | None, State],
) -> list[Transition]:
    """Transitions at the given seconds after START: (seconds, from_state, to_state)."""
    return [
        Transition(
            run_id="r",
            from_state=from_state,
            to_state=to_state,
            reason="test",
            created_at=(START + timedelta(seconds=seconds)).isoformat(),
        )
        for seconds, from_state, to_state in steps
    ]


# The happy path of a run that imports an adapter, with a person's steps.
# Seconds: the suite waits for approval from 3 to 50, while training works
# until 10; the report waits from 60 to 100.
_HAPPY = (
    (0, None, State.REQUEST),
    (1, State.REQUEST, State.CONFIGURED),
    (2, State.CONFIGURED, State.PREFLIGHT),
    (2, State.CONFIGURED, State.SUITE_CHECK),
    (3, State.SUITE_CHECK, State.EVAL_DRAFT),
    (3, State.EVAL_DRAFT, State.AWAITING_APPROVAL),
    (4, State.PREFLIGHT, State.DATA),
    (5, State.DATA, State.TRAINING),
    (10, State.TRAINING, State.AUDIT_RUN),
    (50, State.AWAITING_APPROVAL, State.SUITE_FROZEN),
    (51, State.SUITE_FROZEN, State.AUDIT_RUN),
    (58, State.AUDIT_RUN, State.INVESTIGATE),
    (60, State.INVESTIGATE, State.REPORT_READY),
    (100, State.REPORT_READY, State.DONE),
)


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


# The rule, on exact timestamps


def test_waits_count_only_once_no_branch_has_machine_work() -> None:
    # Approval wait 3-50, but training works until 10: only 10-50 counts.
    # Report wait 60-100 counts in full. 40 + 40 = 80.
    assert person_wait_s(_moves(*_HAPPY)) == 80


def test_training_during_the_approval_wait_is_machine_time() -> None:
    # Training ends at 49, one second before approval: only 49-50 is waiting.
    steps = [(49 if s == 10 else s, f, t) for s, f, t in _HAPPY]
    steps.sort(key=lambda step: step[0])
    assert person_wait_s(_moves(*steps)) == 1 + 40


def test_a_run_with_no_persons_step_waited_zero() -> None:
    moves = _moves(
        (0, None, State.REQUEST),
        (1, State.REQUEST, State.CONFIGURED),
        (2, State.CONFIGURED, State.PREFLIGHT),
        (2, State.CONFIGURED, State.SUITE_CHECK),
        (3, State.SUITE_CHECK, State.SUITE_FROZEN),
        (9, State.PREFLIGHT, State.BLOCKED),
    )
    assert person_wait_s(moves) == 0


def test_a_rejected_suite_waits_until_the_rejection() -> None:
    moves = _moves(
        (0, None, State.REQUEST),
        (1, State.REQUEST, State.CONFIGURED),
        (2, State.CONFIGURED, State.PREFLIGHT),
        (2, State.CONFIGURED, State.SUITE_CHECK),
        (3, State.SUITE_CHECK, State.EVAL_DRAFT),
        (3, State.EVAL_DRAFT, State.AWAITING_APPROVAL),
        (4, State.PREFLIGHT, State.DATA),
        (5, State.DATA, State.TRAINING),
        (8, State.TRAINING, State.AUDIT_RUN),
        (30, State.AWAITING_APPROVAL, State.BLOCKED),
    )
    assert person_wait_s(moves) == 22


def test_a_dataset_review_with_the_suite_frozen_counts_as_waiting() -> None:
    # The eval branch reaches AUDIT_RUN alone at 4 and waits there for training,
    # which is stuck at NEEDS_REVIEW from 5 to 25: that is a person's wait.
    moves = _moves(
        (0, None, State.REQUEST),
        (1, State.REQUEST, State.CONFIGURED),
        (2, State.CONFIGURED, State.PREFLIGHT),
        (2, State.CONFIGURED, State.SUITE_CHECK),
        (3, State.SUITE_CHECK, State.SUITE_FROZEN),
        (4, State.SUITE_FROZEN, State.AUDIT_RUN),
        (4, State.PREFLIGHT, State.DATA),
        (5, State.DATA, State.NEEDS_REVIEW),
        (25, State.NEEDS_REVIEW, State.DATA),
        (26, State.DATA, State.TRAINING),
        (30, State.TRAINING, State.AUDIT_RUN),
        (35, State.AUDIT_RUN, State.FAILED),
    )
    assert person_wait_s(moves) == 20


def test_a_run_paused_now_does_not_count_its_current_wait() -> None:
    # Stopped at REPORT_READY with no later move: end_to_end_s stops at 60 too.
    assert person_wait_s(_moves(*_HAPPY[:-1])) == 40


def test_no_moves_or_one_move_waited_zero() -> None:
    assert person_wait_s([]) == 0
    assert person_wait_s(_moves((0, None, State.REQUEST))) == 0


def _at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


def test_a_wait_ends_where_the_waiting_states_handler_starts() -> None:
    # The approval handler starts at 48 (move at 50), the report handler at 97 (move at 100).
    starts = [(State.AWAITING_APPROVAL, _at(48)), (State.REPORT_READY, _at(97))]
    assert person_wait_s(_moves(*_HAPPY), starts) == (48 - 10) + (97 - 60)


def test_other_handler_starts_do_not_end_a_wait() -> None:
    starts = [
        (State.TRAINING, _at(30)),  # Not a person's step: machine work is handled apart.
        (State.AWAITING_APPROVAL, _at(5)),  # Before the approval stretch began at 10.
        (State.REPORT_READY, _at(101)),  # After the move out of the report wait.
    ]
    assert person_wait_s(_moves(*_HAPPY), starts) == person_wait_s(_moves(*_HAPPY)) == 80


def test_a_start_on_either_edge_of_the_stretch_counts() -> None:
    assert person_wait_s(_moves(*_HAPPY), [(State.REPORT_READY, _at(60))]) == 40 + 0
    assert person_wait_s(_moves(*_HAPPY), [(State.REPORT_READY, _at(100))]) == 40 + 40


def test_two_starts_in_one_stretch_end_it_at_the_first() -> None:
    # Only two resumes racing can do this; the machine was at work from the first.
    starts = [(State.REPORT_READY, _at(95)), (State.REPORT_READY, _at(70))]
    assert person_wait_s(_moves(*_HAPPY), starts) == 40 + (70 - 60)


# Training waits at NEEDS_REVIEW (5-52) while the suite waits for approval (3-53).
_BOTH_WAIT = (
    (0, None, State.REQUEST),
    (1, State.REQUEST, State.CONFIGURED),
    (2, State.CONFIGURED, State.PREFLIGHT),
    (2, State.CONFIGURED, State.SUITE_CHECK),
    (3, State.SUITE_CHECK, State.EVAL_DRAFT),
    (3, State.EVAL_DRAFT, State.AWAITING_APPROVAL),
    (4, State.PREFLIGHT, State.DATA),
    (5, State.DATA, State.NEEDS_REVIEW),
    (52, State.NEEDS_REVIEW, State.DATA),
    (53, State.AWAITING_APPROVAL, State.SUITE_FROZEN),
    (60, State.DATA, State.FAILED),
)


def test_with_two_branches_waiting_the_first_handler_to_start_ends_the_wait() -> None:
    # The approval handler starts at 49, before NEEDS_REVIEW's at 51, though
    # NEEDS_REVIEW's move is saved first. From 49 the machine was at work.
    starts = [(State.AWAITING_APPROVAL, _at(49)), (State.NEEDS_REVIEW, _at(51))]
    assert person_wait_s(_moves(*_BOTH_WAIT), starts) == 49 - 5
    assert person_wait_s(_moves(*_BOTH_WAIT)) == 52 - 5


def test_a_second_visit_to_needs_review_is_not_ended_by_the_first_visits_handler() -> None:
    steps = (
        *_BOTH_WAIT[:8],  # NEEDS_REVIEW from 5.
        (20, State.NEEDS_REVIEW, State.DATA),
        (25, State.DATA, State.NEEDS_REVIEW),
        (60, State.NEEDS_REVIEW, State.DATA),
        (61, State.DATA, State.FAILED),
    )
    starts = [(State.NEEDS_REVIEW, _at(18)), (State.NEEDS_REVIEW, _at(57))]
    assert person_wait_s(_moves(*steps), starts) == (18 - 5) + (57 - 25)


def test_a_state_given_as_text_still_counts() -> None:
    starts = [("REPORT_READY", _at(97))]  # State is a StrEnum; text is the same state.
    assert person_wait_s(_moves(*_HAPPY), starts) == 40 + 37  # type: ignore[arg-type]


# Through the public entry points


def _slow_training(seconds: float) -> dict[State, Handler]:
    """Stubs, with a TRAINING handler that works for the given seconds."""

    def training(run: RunContext) -> Step:
        time.sleep(seconds)
        return Step(State.AUDIT_RUN, "trained", Usage())

    handlers = stub_handlers()
    handlers[State.TRAINING] = training
    return handlers


def test_training_while_the_suite_waits_stays_machine_time_through_the_real_graph(
    db: RunDatabase,
) -> None:
    # The suite reaches AWAITING_APPROVAL before training starts its 0.5 s of work,
    # and the person approves 0.1 s after training ends. Counting the whole approval
    # stretch as waiting would give about 0.6 s; the rule gives about 0.1 s.
    handlers = _slow_training(0.5)
    paused = run_request(REQUEST, db, handlers)
    assert paused.to_state is State.AWAITING_APPROVAL
    time.sleep(0.1)
    db.record_decision(paused.run_id, State.AWAITING_APPROVAL, "approve", "alice@example.com")
    paused = resume_run(paused.run_id, db, handlers)
    assert paused.to_state is State.REPORT_READY
    db.record_decision(paused.run_id, State.REPORT_READY, "ship", "alice@example.com")
    end = resume_run(paused.run_id, db, handlers)
    assert end.to_state is State.DONE

    report = build_cost_report(db, end.run_id)
    assert report["cost_report_version"] == COST_REPORT_VERSION == 7
    assert 0.1 <= report["person_wait_s"] < 0.45
    assert report["machine_s"] >= 0.5
    assert report["machine_s"] == pytest.approx(report["end_to_end_s"] - report["person_wait_s"])
    assert report["machine_s"] <= report["end_to_end_s"]
    text = format_cost_report(report)
    assert "machine time:" in text and "(the latency number)" in text
    assert "waiting for a person" in text


def test_a_persons_wait_through_the_real_graph_is_counted_and_kept_out_of_machine_time(
    db: RunDatabase,
) -> None:
    paused = run_request(REQUEST, db)
    time.sleep(0.3)
    db.record_decision(paused.run_id, State.AWAITING_APPROVAL, "approve", "alice@example.com")
    paused = resume_run(paused.run_id, db)
    time.sleep(0.2)
    db.record_decision(paused.run_id, State.REPORT_READY, "ship", "alice@example.com")
    end = resume_run(paused.run_id, db)
    assert end.to_state is State.DONE

    report = build_cost_report(db, end.run_id)
    assert report["person_wait_s"] >= 0.5
    assert 0 <= report["machine_s"] <= report["end_to_end_s"] - 0.5


def test_a_slow_report_handler_after_the_decision_is_machine_time_not_waiting(
    db: RunDatabase,
) -> None:
    # REPORT_READY's handler works 0.4 s once the person decided. Ending the wait
    # at the move out of REPORT_READY would count that 0.4 s as waiting.
    def report_ready(run: RunContext) -> Step:
        time.sleep(0.4)
        return Step(State.DONE, "shipped", Usage())

    handlers = stub_handlers()
    handlers[State.REPORT_READY] = report_ready
    paused = run_request(REQUEST, db, handlers)
    db.record_decision(paused.run_id, State.AWAITING_APPROVAL, "approve", "alice@example.com")
    paused = resume_run(paused.run_id, db, handlers)
    assert paused.to_state is State.REPORT_READY
    db.record_decision(paused.run_id, State.REPORT_READY, "ship", "alice@example.com")
    end = resume_run(paused.run_id, db, handlers)
    assert end.to_state is State.DONE

    report = build_cost_report(db, end.run_id)
    assert report["person_wait_s"] < 0.3
    assert report["machine_s"] >= 0.4


def test_handler_runs_save_when_the_handler_started(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    started = datetime.now(UTC)
    db.record_handler_run(run_id, State.REQUEST, 0.25, Usage(), started_at=started)
    with sqlite3.connect(db.path) as conn:
        [(saved,)] = conn.execute("SELECT started_at FROM handler_runs").fetchall()
    assert datetime.fromisoformat(saved) == started


@pytest.mark.parametrize("bad", [datetime(2026, 11, 30, 12, 0), "2026-11-30T12:00:00+00:00"])
def test_a_start_without_a_timezone_or_not_a_time_is_refused(db: RunDatabase, bad: Any) -> None:
    run_id = db.create_run(REQUEST)
    with pytest.raises(ValueError, match="started_at"):
        db.record_handler_run(run_id, State.REQUEST, 0.1, Usage(), started_at=bad)


def test_a_handler_run_saved_before_started_at_falls_back_to_end_less_elapsed(
    db: RunDatabase,
) -> None:
    # Older rows have no started_at; the start is then created_at - elapsed_s.
    paused = run_request(REQUEST, db)
    db.record_decision(paused.run_id, State.AWAITING_APPROVAL, "approve", "alice@example.com")
    paused = resume_run(paused.run_id, db)
    time.sleep(0.2)
    db.record_decision(paused.run_id, State.REPORT_READY, "ship", "alice@example.com")
    end = resume_run(paused.run_id, db)
    saved = db.measurements(end.run_id).person_wait_s
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE handler_runs SET started_at = NULL")
    derived = db.measurements(end.run_id).person_wait_s
    assert saved >= 0.2 and derived == pytest.approx(saved, abs=0.05)


def test_a_run_that_never_waits_has_machine_time_equal_to_end_to_end(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.SUITE_CHECK] = lambda run: Step(State.SUITE_FROZEN, "frozen suite", Usage())
    handlers[State.PREFLIGHT] = lambda run: Step(State.BLOCKED, "tool calls failed", Usage())
    end = run_request(REQUEST, db, handlers)
    assert db.terminal_state(end.run_id).to_state is State.BLOCKED
    states = {move.to_state for move in db.transitions(end.run_id)}
    assert not states & {State.AWAITING_APPROVAL, State.NEEDS_REVIEW, State.REPORT_READY}

    report = build_cost_report(db, end.run_id)
    assert report["person_wait_s"] == 0
    assert report["machine_s"] == report["end_to_end_s"] > 0


def test_the_report_says_what_each_dollar_field_covers(db: RunDatabase) -> None:
    end = run_request(REQUEST, db)
    report = build_cost_report(db, end.run_id)
    assert report["spend_meaning"] == SPEND_MEANING
    assert set(SPEND_MEANING) == {"hosted_api_usd", "gpu_usd"}
    hosted, gpu = SPEND_MEANING["hosted_api_usd"], SPEND_MEANING["gpu_usd"]
    # Only what the code does today: 0009 is accepted, and gpu_usd is episode seconds
    # plus the auditor agent's call seconds when the run file has an agents block (#152).
    assert "not tracked" in hosted and "decision 0009)" in hosted and "proposed" not in hosted
    assert "episode seconds" in gpu and "tool calls" in gpu and "lower bound" in gpu
    assert "INVESTIGATE" in gpu and "agents.gpu_usd_per_hour" in gpu
    assert "unknown" in gpu and "not as 0" in gpu
    assert report["setup_and_model_loading_s"] is None
    assert "benchmarks/README.md" in report["setup_and_model_loading_note"]
    # The report is a copy: changing it cannot change the next report.
    report["spend_meaning"]["gpu_usd"] = "changed"
    assert "lower bound" in SPEND_MEANING["gpu_usd"]


def test_a_clock_that_steps_back_during_a_wait_counts_zero_not_negative() -> None:
    # The report wait's closing move is stamped before its opening move.
    steps = [*_HAPPY[:-1], (55, State.REPORT_READY, State.DONE)]
    assert person_wait_s(_moves(*steps)) == 40  # The approval wait; the stepped gap adds 0.


def test_measurements_carry_machine_time_and_log_it(db: RunDatabase) -> None:
    end = run_request(REQUEST, db)
    measured = db.measurements(end.run_id)
    assert measured.machine_s == measured.end_to_end_s - measured.person_wait_s
    assert f"machine_s={measured.machine_s:.3f}" in measured.summary()
