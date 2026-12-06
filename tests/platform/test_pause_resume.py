"""Pause at a person's step, and resume later (Platform, week 5).

Tests go through the public entry points other code uses: run_request,
resume_run, RunDatabase.record_decision, run_with_fake_approvals and main.run.
Each rule is checked from both sides: the wrong move is refused, the right one
goes through.
"""

import json
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from tunecheck import main as cli
from tunecheck.platform.database import (
    DecisionRefusedError,
    RunDatabase,
    RunFinishedError,
    RunNotFoundError,
    Usage,
)
from tunecheck.platform.fake_approver import (
    FAKE_APPROVER,
    run_with_fake_approvals,
)
from tunecheck.platform.graph import ResumeRefusedError, build_graph, resume_run, run_request
from tunecheck.platform.handlers import Handler, RunContext, Step, stub_handlers
from tunecheck.platform.states import LEGAL_TRANSITIONS, WAITING_STATES, State

REQUEST = "fine-tune Qwen3-8B on our support tickets"
ALICE = "alice@example.com"


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


def _counted(
    state: State,
    handler: Handler,
    calls: Counter[State],
) -> Handler:
    """Wrap a handler so each call is counted."""

    def counted(
        run: RunContext,
    ) -> Step:
        calls[state] += 1
        return handler(run)

    return counted


def _counting_handlers(
    calls: Counter[State],
) -> dict[State, Handler]:
    """Stub handlers that count how often each state's handler ran."""
    return {state: _counted(state, h, calls) for state, h in stub_handlers().items()}


def _decide(
    db: RunDatabase,
    run_id: str,
    state: State,
    choice: str,
) -> None:
    db.record_decision(run_id, state, choice, ALICE)


def _to_report_ready(
    db: RunDatabase,
    handlers: dict[State, Handler] | None = None,
) -> str:
    """Run to the first stop, approve the suite, and resume: the run now waits at REPORT_READY."""
    first = run_request(REQUEST, db, handlers)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    assert resume_run(first.run_id, db, handlers).to_state is State.REPORT_READY
    return first.run_id


# The three stops


def test_a_run_stops_at_awaiting_approval_with_its_state_saved(db: RunDatabase) -> None:
    calls: Counter[State] = Counter()
    move = run_request(REQUEST, db, _counting_handlers(calls))
    assert move.to_state is State.AWAITING_APPROVAL
    assert db.terminal_state(move.run_id) is None
    assert State.AWAITING_APPROVAL in db.waiting_states(move.run_id)
    assert calls[State.AWAITING_APPROVAL] == 0  # No handler runs until a person decides.
    assert calls[State.AUDIT_RUN] == 0


def test_a_run_stops_at_needs_review(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.DATA] = lambda run: Step(State.NEEDS_REVIEW, "license unclear")
    move = run_request(REQUEST, db, handlers)
    assert db.terminal_state(move.run_id) is None
    assert move.to_state in {State.NEEDS_REVIEW, State.AWAITING_APPROVAL}
    assert set(db.waiting_states(move.run_id)) == {State.NEEDS_REVIEW, State.AWAITING_APPROVAL}


def test_a_run_stops_at_report_ready(db: RunDatabase) -> None:
    run_id = _to_report_ready(db)
    assert db.terminal_state(run_id) is None
    assert db.waiting_states(run_id) == [State.REPORT_READY]


def test_every_waiting_move_is_a_legal_transition() -> None:
    for state, choices in WAITING_STATES.items():
        for target in choices.values():
            assert target in LEGAL_TRANSITIONS[state]


# Resuming


def test_resume_after_approval_goes_on_to_done_and_records_the_person(db: RunDatabase) -> None:
    run_id = _to_report_ready(db)
    db.record_decision(run_id, State.REPORT_READY, "ship", ALICE, note="looks fine")
    end = resume_run(run_id, db)
    assert end.to_state is State.DONE
    assert ALICE in end.reason
    assert end.outputs["decision"]["choice"] == "ship"
    assert end.outputs["decision"]["note"] == "looks fine"
    frozen = next(m for m in db.transitions(run_id) if m.from_state is State.AWAITING_APPROVAL)
    assert frozen.to_state is State.SUITE_FROZEN
    assert ALICE in frozen.reason
    assert frozen.outputs["decision"]["decided_by"] == ALICE
    assert frozen.outputs["decision"]["decided_at"].endswith("+00:00")


@pytest.mark.parametrize(
    ("choice", "words"),
    [("ship", "ship"), ("revise", "revise"), ("keep_baseline", "keep the baseline")],
)
def test_the_end_reason_says_what_was_decided_not_stub(
    db: RunDatabase,
    choice: str,
    words: str,
) -> None:
    run_id = _to_report_ready(db)
    db.record_decision(run_id, State.REPORT_READY, choice, ALICE)
    end = resume_run(run_id, db)
    assert end.to_state is State.DONE
    assert "stub" not in end.reason
    assert end.reason.startswith("report accepted: ")
    assert words in end.reason
    assert f"decided {choice!r} by {ALICE}" in end.reason


def test_rejecting_the_suite_blocks_the_run_and_names_the_person(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "reject")
    end = resume_run(first.run_id, db)
    assert end.to_state is State.BLOCKED
    assert ALICE in end.reason
    assert end.outputs["decision"]["choice"] == "reject"
    assert db.waiting_states(first.run_id) == []


def test_stopping_at_needs_review_blocks_the_run_and_names_the_person(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.DATA] = lambda run: Step(State.NEEDS_REVIEW, "license unclear")
    first = run_request(REQUEST, db, handlers)
    _decide(db, first.run_id, State.NEEDS_REVIEW, "stop")
    end = resume_run(first.run_id, db, handlers)
    assert end.to_state is State.BLOCKED
    assert end.from_state is State.NEEDS_REVIEW
    assert ALICE in end.reason


def test_needs_review_visited_twice_needs_two_decisions(db: RunDatabase) -> None:
    visits = []

    def data(run: RunContext) -> Step:
        visits.append(run.run_id)
        if len(visits) < 3:
            return Step(State.NEEDS_REVIEW, f"license unclear, visit {len(visits)}")
        return Step(State.TRAINING, "dataset versioned")

    handlers = stub_handlers()
    handlers[State.DATA] = data
    first = run_request(REQUEST, db, handlers)
    run_id = first.run_id
    _decide(db, run_id, State.NEEDS_REVIEW, "clear")
    resume_run(run_id, db, handlers)
    # Second visit: the first decision does not count for it.
    assert State.NEEDS_REVIEW in db.waiting_states(run_id)
    assert db.decision_for(run_id, State.NEEDS_REVIEW) is None
    with pytest.raises(ResumeRefusedError, match="no decision"):
        resume_run(run_id, db, handlers)
    _decide(db, run_id, State.NEEDS_REVIEW, "clear")
    with pytest.raises(DecisionRefusedError, match="already has a decision"):
        _decide(db, run_id, State.NEEDS_REVIEW, "stop")
    resume_run(run_id, db, handlers)
    assert len(visits) == 3
    assert State.NEEDS_REVIEW not in db.waiting_states(run_id)


def test_resume_is_refused_when_the_run_is_not_waiting(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)  # In REQUEST: not a person's step.
    with pytest.raises(ResumeRefusedError, match="not waiting"):
        resume_run(run_id, db)
    assert len(db.transitions(run_id)) == 1


def test_resume_is_refused_when_nothing_is_decided_and_changes_nothing(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    before = db.transitions(first.run_id)
    with pytest.raises(ResumeRefusedError, match="no decision"):
        resume_run(first.run_id, db)
    assert db.transitions(first.run_id) == before


def test_resume_is_refused_for_a_run_that_ended_and_one_that_does_not_exist(
    db: RunDatabase,
) -> None:
    ended = run_with_fake_approvals(REQUEST, db)
    with pytest.raises(RunFinishedError):
        resume_run(ended.run_id, db)
    with pytest.raises(RunNotFoundError):
        resume_run("no-such-run", db)


def test_resuming_twice_does_not_repeat_a_decision(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    resume_run(first.run_id, db)
    with pytest.raises(ResumeRefusedError, match="no decision"):
        resume_run(first.run_id, db)  # Now waiting at REPORT_READY, not yet decided.


# record_decision


def test_record_decision_saves_who_and_when(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    saved = db.record_decision(
        first.run_id, State.AWAITING_APPROVAL, "approve", f"  {ALICE} ", "reviewed 20 cases"
    )
    assert saved.decided_by == ALICE
    assert saved.decided_at.endswith("+00:00")
    assert db.decision_for(first.run_id, State.AWAITING_APPROVAL) == saved


def test_record_decision_refuses_a_state_the_run_is_not_waiting_in(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    for state in (State.NEEDS_REVIEW, State.REPORT_READY, State.DATA, State.AUDIT_RUN):
        with pytest.raises(DecisionRefusedError, match="not waiting"):
            db.record_decision(first.run_id, state, "approve", ALICE)
    assert db.decision_for(first.run_id, State.NEEDS_REVIEW) is None


def test_record_decision_refuses_a_choice_the_state_does_not_allow(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    for choice in ("clear", "ship", "APPROVE", "", "approve "):
        with pytest.raises(DecisionRefusedError, match="not a choice"):
            db.record_decision(first.run_id, State.AWAITING_APPROVAL, choice, ALICE)
    assert db.decision_for(first.run_id, State.AWAITING_APPROVAL) is None


@pytest.mark.parametrize("name", ["", "   ", "\n"])
def test_record_decision_refuses_a_blank_name(db: RunDatabase, name: str) -> None:
    first = run_request(REQUEST, db)
    with pytest.raises(DecisionRefusedError, match="name"):
        db.record_decision(first.run_id, State.AWAITING_APPROVAL, "approve", name)
    assert db.decision_for(first.run_id, State.AWAITING_APPROVAL) is None


def test_record_decision_refuses_a_name_that_is_not_text(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    with pytest.raises(DecisionRefusedError):
        db.record_decision(first.run_id, State.AWAITING_APPROVAL, "approve", None)  # type: ignore[arg-type]


def test_record_decision_refuses_a_second_decision_for_the_same_visit(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    with pytest.raises(DecisionRefusedError, match="already has a decision"):
        _decide(db, first.run_id, State.AWAITING_APPROVAL, "reject")
    assert db.decision_for(first.run_id, State.AWAITING_APPROVAL).choice == "approve"


def test_record_decision_refuses_an_ended_or_unknown_run(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    db.fail_run(first.run_id, "cancelled")
    with pytest.raises(RunFinishedError):
        _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    with pytest.raises(RunNotFoundError):
        _decide(db, "no-such-run", State.AWAITING_APPROVAL, "approve")


def test_record_decision_refuses_something_that_is_not_a_state(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    with pytest.raises(DecisionRefusedError):
        db.record_decision(first.run_id, "NOT_A_STATE", "approve", ALICE)  # type: ignore[arg-type]


# A handler can never overrule a person


def test_the_handler_is_given_the_decision(db: RunDatabase) -> None:
    seen = []

    def awaiting(run: RunContext) -> Step:
        seen.append(run.decision)
        return Step(State.SUITE_FROZEN, "suite frozen")

    handlers = stub_handlers()
    handlers[State.AWAITING_APPROVAL] = awaiting
    first = run_request(REQUEST, db, handlers)
    assert seen == []
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    resume_run(first.run_id, db, handlers)
    assert [d.choice for d in seen] == ["approve"]
    assert seen[0].decided_by == ALICE


def test_a_handler_that_disagrees_with_the_decision_fails_the_run(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.AWAITING_APPROVAL] = lambda run: Step(State.SUITE_FROZEN, "freeze anyway")
    first = run_request(REQUEST, db, handlers)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "reject")
    end = resume_run(first.run_id, db, handlers)
    assert end.to_state is State.FAILED
    assert "decided 'reject'" in end.reason
    assert ALICE in end.reason
    assert all(m.to_state is not State.SUITE_FROZEN for m in db.transitions(first.run_id))


def test_a_handler_that_blocks_after_an_approval_fails_the_run(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.AWAITING_APPROVAL] = lambda run: Step(State.BLOCKED, "block anyway")
    first = run_request(REQUEST, db, handlers)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    assert resume_run(first.run_id, db, handlers).to_state is State.FAILED


def test_a_handler_that_crashes_after_a_decision_still_fails_the_run_with_its_error(
    db: RunDatabase,
) -> None:
    def crash(run: RunContext) -> Step:
        raise RuntimeError("boom")

    handlers = stub_handlers()
    handlers[State.AWAITING_APPROVAL] = crash
    first = run_request(REQUEST, db, handlers)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    end = resume_run(first.run_id, db, handlers)
    assert end.to_state is State.FAILED
    assert "boom" in end.reason


# Only the waiting branch stops


def test_training_goes_on_while_the_suite_waits_and_audit_runs_once_after_approval(
    db: RunDatabase,
) -> None:
    calls: Counter[State] = Counter()
    handlers = _counting_handlers(calls)
    first = run_request(REQUEST, db, handlers)
    # Training finished while the eval branch waited for a person.
    assert calls[State.TRAINING] == 1
    assert State.AUDIT_RUN in db.active_states(first.run_id)
    assert calls[State.AUDIT_RUN] == 0
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    resume_run(first.run_id, db, handlers)
    assert calls[State.AUDIT_RUN] == 1
    assert calls[State.TRAINING] == 1  # Resuming did not train again.
    assert calls[State.PREFLIGHT] == calls[State.DATA] == 1


def test_a_suite_approved_while_the_dataset_waits_does_not_start_the_audit(
    db: RunDatabase,
) -> None:
    calls: Counter[State] = Counter()
    reviewed = []

    def data(run: RunContext) -> Step:
        if not reviewed:
            reviewed.append(run.run_id)
            return Step(State.NEEDS_REVIEW, "license unclear")
        return Step(State.TRAINING, "dataset versioned")

    handlers = _counting_handlers(calls)
    handlers[State.DATA] = _counted(State.DATA, data, calls)
    first = run_request(REQUEST, db, handlers)
    run_id = first.run_id
    _decide(db, run_id, State.AWAITING_APPROVAL, "approve")
    resume_run(run_id, db, handlers)
    # The eval branch reached AUDIT_RUN, but training has not: audit must not run.
    assert calls[State.AUDIT_RUN] == 0
    assert db.waiting_states(run_id) == [State.NEEDS_REVIEW]
    _decide(db, run_id, State.NEEDS_REVIEW, "clear")
    resume_run(run_id, db, handlers)
    assert calls[State.AUDIT_RUN] == 1
    assert db.waiting_states(run_id) == [State.REPORT_READY]


def test_a_node_for_a_state_the_run_already_left_does_nothing(db: RunDatabase) -> None:
    calls: Counter[State] = Counter()
    handlers = _counting_handlers(calls)
    first = run_request(REQUEST, db, handlers)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    resume_run(first.run_id, db, handlers)
    moves = len(db.transitions(first.run_id))
    # The run is no longer in PREFLIGHT, DATA, TRAINING or SUITE_CHECK. Nothing
    # about a resume may run their handlers again.
    for state in (State.REQUEST, State.PREFLIGHT, State.DATA, State.TRAINING, State.SUITE_CHECK):
        assert calls[state] == 1
    assert len(db.transitions(first.run_id)) == moves


def test_entering_a_state_the_run_is_not_in_runs_nothing(db: RunDatabase) -> None:
    calls: Counter[State] = Counter()
    run_id = db.create_run(REQUEST)  # In REQUEST. The graph is told to start at DATA.
    graph = build_graph(db, _counting_handlers(calls), entry_states=[State.DATA])
    graph.invoke({"run_id": run_id, "request": REQUEST, "next": {}})
    assert calls == Counter()
    assert db.active_states(run_id) == [State.REQUEST]
    assert len(db.transitions(run_id)) == 1


def test_a_node_does_not_run_its_handler_once_the_other_branch_ended_the_run(
    db: RunDatabase,
) -> None:
    calls: Counter[State] = Counter()
    handlers = _counting_handlers(calls)
    handlers[State.PREFLIGHT] = lambda run: Step(State.BLOCKED, "preflight failed")
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.BLOCKED
    assert calls[State.EVAL_DRAFT] == 0  # The eval branch saw the run had ended.


# Limits across a resume


def test_the_budget_counts_what_was_spent_before_the_pause(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = lambda run: Step(State.DATA, "checked", Usage(hosted_api_usd=0.5))
    first = run_request(REQUEST, db, handlers, max_budget_usd=1.0)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    end = resume_run(first.run_id, db, handlers, max_budget_usd=0.4)
    assert end.to_state is State.FAILED
    assert "hit the budget" in end.reason


def test_a_resume_within_budget_finishes_the_state(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = lambda run: Step(State.DATA, "checked", Usage(hosted_api_usd=0.5))
    first = run_request(REQUEST, db, handlers, max_budget_usd=1.0)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    end = resume_run(first.run_id, db, handlers, max_budget_usd=1.0)
    assert end.to_state is State.REPORT_READY


def test_the_step_limit_applies_to_a_resume(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    end = resume_run(first.run_id, db, max_steps=1)
    assert end.to_state is State.FAILED
    assert "max_steps=1" in end.reason


@pytest.mark.parametrize(
    ("max_steps", "max_budget_usd"),
    [(0, 1.0), (-1, 1.0), (5, -0.1), (5, float("nan"))],
)
def test_resume_refuses_limits_out_of_range(
    db: RunDatabase,
    max_steps: int,
    max_budget_usd: float,
) -> None:
    first = run_request(REQUEST, db)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    with pytest.raises(ValueError, match="must be at least"):
        resume_run(first.run_id, db, max_steps=max_steps, max_budget_usd=max_budget_usd)
    assert db.waiting_states(first.run_id) == [State.AWAITING_APPROVAL]


def test_resume_refuses_incomplete_handlers(db: RunDatabase) -> None:
    first = run_request(REQUEST, db)
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "approve")
    handlers = stub_handlers()
    del handlers[State.DATA]
    with pytest.raises(ValueError, match="DATA"):
        resume_run(first.run_id, db, handlers)


# The database file


def test_a_schema_3_file_gets_the_decisions_table_and_keeps_its_runs(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    first = run_request(REQUEST, RunDatabase(path))
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE handler_runs DROP COLUMN started_at")
        conn.execute("DROP TABLE heartbeats")
        conn.execute("DROP TABLE agent_calls")
        conn.execute("DROP TABLE decisions")
        conn.execute("PRAGMA user_version = 3")
    reopened = RunDatabase(path)
    assert State.AWAITING_APPROVAL in reopened.waiting_states(first.run_id)
    reopened.record_decision(first.run_id, State.AWAITING_APPROVAL, "approve", ALICE)
    assert resume_run(first.run_id, reopened).to_state is State.REPORT_READY


# The cost file


def test_the_cost_file_exists_for_a_waiting_run_and_is_updated_after_a_resume(
    db: RunDatabase,
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    first = run_request(REQUEST, db, runs_dir=runs)
    path = runs / first.run_id / "cost_and_latency.json"
    assert json.loads(path.read_text())["ended_in"] is None
    _decide(db, first.run_id, State.AWAITING_APPROVAL, "reject")
    resume_run(first.run_id, db, runs_dir=runs)
    assert json.loads(path.read_text())["ended_in"] == "BLOCKED"


# The fake approver


def test_the_fake_approver_takes_a_run_to_done_and_signs_every_decision(db: RunDatabase) -> None:
    end = run_with_fake_approvals(REQUEST, db)
    assert end.to_state is State.DONE
    decided = [m for m in db.transitions(end.run_id) if "decision" in m.outputs]
    assert [m.from_state for m in decided] == [State.AWAITING_APPROVAL, State.REPORT_READY]
    for move in decided:
        assert move.outputs["decision"]["decided_by"] == FAKE_APPROVER
        assert FAKE_APPROVER in move.reason
    assert decided[1].outputs["decision"]["choice"] == "keep_baseline"


def test_the_fake_approver_can_be_told_to_reject(db: RunDatabase) -> None:
    end = run_with_fake_approvals(REQUEST, db, choices={State.AWAITING_APPROVAL: "reject"})
    assert end.to_state is State.BLOCKED
    assert FAKE_APPROVER in end.reason


def test_the_fake_approver_stops_after_its_round_limit(db: RunDatabase) -> None:
    end = run_with_fake_approvals(REQUEST, db, max_rounds=0)
    assert end.to_state is State.AWAITING_APPROVAL
    assert db.terminal_state(end.run_id) is None


def test_nothing_approves_by_default(db: RunDatabase) -> None:
    move = run_request(REQUEST, db)
    assert db.decision_for(move.run_id, State.AWAITING_APPROVAL) is None


# The command line


def test_main_run_returns_the_waiting_move_without_fake_approvals(tmp_path: Path) -> None:
    move = cli.run(REQUEST, db_path=tmp_path / "runs.db")
    assert move.to_state is State.AWAITING_APPROVAL


def test_main_run_with_fake_approvals_ends_done_and_the_record_says_they_were_fake(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runs.db"
    end = cli.run(REQUEST, db_path=path, fake_approvals=True)
    assert end.to_state is State.DONE
    reasons = [m.reason for m in RunDatabase(path).transitions(end.run_id)]
    assert any(FAKE_APPROVER in reason for reason in reasons)
