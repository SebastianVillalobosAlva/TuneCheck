"""The LangGraph graph that moves a run through its states.

One graph node per state. Each node calls that state's handler, checks the
answer against the state machine, and saves the move to the run database before
the run goes on. The graph's edges are built from LEGAL_TRANSITIONS, so the
graph cannot contain a move the state machine does not allow.

CONFIGURED splits the run in two: the training branch (PREFLIGHT, DATA,
TRAINING) and the eval branch (SUITE_CHECK onward) run in parallel. AUDIT_RUN
is a deferred node: LangGraph runs it once, after both branches have finished
their other steps, so the adapter is ready and the suite is frozen. The run
database refuses to leave AUDIT_RUN unless both branches arrived.

A run stops at the states where a person decides (WAITING_STATES): its node
ends that branch without calling the handler, and the run stays in that state
in the database. Only that branch stops, so training can go on while a person
approves the suite. record_decision saves the person's choice, and resume_run
carries on from the saved state. The handler then runs with the decision in
its RunContext, and the move it picks must be the one the decision leads to.

LangGraph finishes every node of a step before the next step starts, so the two
branches advance in lock-step: a slow PREFLIGHT delays EVAL_DRAFT. A state's
transition timestamp therefore does not show how long it took. Each handler's
own elapsed time is measured here and saved in handler_runs instead.
"""

import logging
import math
import operator
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from tunecheck.contracts import RunConfig
from tunecheck.platform.cost_report import write_cost_report
from tunecheck.platform.database import (
    Decision,
    MoveRefusedError,
    RunDatabase,
    RunFinishedError,
    Transition,
    Usage,
)
from tunecheck.platform.guardrail import Guardrail, guard_request, rule_guardrail
from tunecheck.platform.handlers import (
    CONFIG_KEY,
    STATES_WITH_HANDLERS,
    Handler,
    RunContext,
    Step,
    stub_handlers,
)
from tunecheck.platform.heartbeat import HEARTBEAT_INTERVAL_S, beating
from tunecheck.platform.request_reader import read_then_check
from tunecheck.platform.states import (
    BRANCHES_JOINED,
    LEGAL_TRANSITIONS,
    TERMINAL_STATES,
    WAITING_STATES,
    IllegalTransitionError,
    State,
)

logger = logging.getLogger(__name__)

MAX_STEPS: int = 50
MAX_BUDGET_USD: float = 1.00


class ResumeRefusedError(ValueError):
    """Raised when resume_run is called for a run that is not waiting, or has no decision."""


class _GraphState(TypedDict):
    """What LangGraph passes between nodes. The database holds the real record.

    next maps each node to where it routes. The two branches write different
    keys, and operator.or_ merges their dicts, so parallel nodes never clash.
    """

    run_id: str
    request: str
    next: Annotated[dict[str, str], operator.or_]


def _context(
    db: RunDatabase,
    run_id: str,
    request: str,
    state: State | None = None,
    max_budget_usd: float | None = None,
) -> RunContext:
    """Build what a handler is told, from the saved moves.

    Every move out of a state replaces that state's outputs, even with {}, so a
    retry that produces nothing does not leave the failed attempt's outputs.

    A retry on the same model keeps TRAINING's outputs, so the handler can read
    a checkpoint from the failed attempt. A switch to another model (the move
    from TRAINING_FAILED to PREFLIGHT) clears them: a checkpoint from one base
    model must not be mistaken for a usable one on another. The failed attempt
    stays in the saved moves.

    For a waiting state, the person's decision for the current visit is included.
    max_budget_usd and what the run has spent so far go in too, so a handler about
    to start an expensive step can check the budget first.
    """
    outputs: dict[State, dict[str, Any]] = {}
    config = None
    for row in db.transitions(run_id):
        if row.from_state is not None:
            outputs[row.from_state] = row.outputs
        if (row.from_state, row.to_state) == (State.TRAINING_FAILED, State.PREFLIGHT):
            outputs.pop(State.TRAINING, None)
        if CONFIG_KEY in row.outputs:
            config = RunConfig.model_validate(row.outputs[CONFIG_KEY])
    decision = db.decision_for(run_id, state) if state in WAITING_STATES else None
    return RunContext(
        run_id,
        request,
        outputs,
        config,
        decision,
        db.record_agent_call,
        max_budget_usd,
        db.spent_usd(run_id),
    )


# For an existing adapter there is no dataset to check and nothing to train. The run
# still passes through DATA and TRAINING (the state machine has no shortcut), but
# code records the move and no handler runs, so no agent can spend GPU money or
# swap in its own adapter. Each entry is the move out of that state, and its reason.
_NO_WORK_FOR_EXISTING_ADAPTER: dict[State, tuple[State, str]] = {
    State.DATA: (State.TRAINING, "no dataset to check: existing adapter"),
    State.TRAINING: (State.AUDIT_RUN, "no training: existing adapter"),
}


def _skip_for_existing_adapter(
    state: State,
    run: RunContext,
) -> Step | None:
    """The recorded no-op move for DATA or TRAINING on an existing adapter, else None."""
    if state not in _NO_WORK_FOR_EXISTING_ADAPTER:
        return None
    if run.config is None or run.config.candidate.source != "existing_adapter":
        return None
    next_state, reason = _NO_WORK_FOR_EXISTING_ADAPTER[state]
    outputs: dict[str, Any] = {"skipped": "existing adapter"}
    if state is State.TRAINING:
        outputs["adapter"] = run.config.candidate.adapter
    return Step(next_state, reason, Usage(), outputs)


def _run_handler(
    state: State,
    handler: Handler,
    run: RunContext,
) -> Step:
    """Call a handler. A crash or a wrong return type becomes a move to FAILED."""
    try:
        step = handler(run)
    except Exception as exc:
        logger.exception(f"run {run.run_id}: {state} handler raised")
        return Step(State.FAILED, f"{state} handler raised {type(exc).__name__}: {exc}")
    if not isinstance(step, Step):
        return Step(State.FAILED, f"{state} handler returned {type(step).__name__}, not a Step")
    if not isinstance(step.next_state, str):
        kind = type(step.next_state).__name__
        return Step(State.FAILED, f"{state} handler chose a {kind}, not a State")
    if step.usage is None:
        return step
    if not isinstance(step.usage, Usage):
        kind = type(step.usage).__name__
        return Step(State.FAILED, f"{state} handler reported bad usage: a {kind}, not a Usage")
    problem = step.usage.problem()
    if problem:
        return Step(State.FAILED, f"{state} handler reported bad usage: {problem}")
    return step


def _follow_decision(
    state: State,
    step: Step,
    decision: Decision | None,
) -> Step:
    """Check a waiting state's move against the person's decision, and record who decided.

    A handler can never overrule a person: a move to anywhere but where the
    decision leads becomes a move to FAILED saying so. A move to FAILED is kept,
    since a crash is a crash. The move that is kept carries the person and the
    time in its reason and outputs, so the transition record shows them too.
    """
    if decision is None or not isinstance(step.outputs, dict):
        return step
    if step.next_state == State.FAILED:
        return step
    expected = WAITING_STATES[state][decision.choice]
    if step.next_state != expected:
        return Step(
            State.FAILED,
            f"{state} handler chose {step.next_state}, but {decision.decided_by} decided "
            f"{decision.choice!r}, which leads to {expected}",
            step.usage,
        )
    who = f"{decision.choice!r} by {decision.decided_by} at {decision.decided_at}"
    recorded = {
        "choice": decision.choice,
        "decided_by": decision.decided_by,
        "decided_at": decision.decided_at,
        "note": decision.note,
    }
    return replace(
        step,
        reason=f"{step.reason} (decided {who})",
        outputs={**step.outputs, "decision": recorded},
    )


def _save(
    db: RunDatabase,
    run_id: str,
    state: State,
    step: Step,
) -> str:
    """Save the move, and return the node to route to (END to stop this branch).

    A move the database refuses (illegal, or an empty reason) is the handler's
    fault, so it is saved as a move to FAILED with the refusal as the reason. If
    the other branch already ended the run, this branch just stops. Any other
    error is a platform problem and is raised.
    """
    try:
        db.record_transition(run_id, state, step.next_state, step.reason, step.outputs)
    except RunFinishedError:
        return END
    except (IllegalTransitionError, MoveRefusedError) as exc:
        logger.error(f"run {run_id}: refused {state} -> {step.next_state!r}: {exc}")
        db.fail_run(run_id, f"refused move: {exc}", from_state=state)
        return END
    if step.next_state in TERMINAL_STATES:
        return END
    return State(step.next_state).value


def _record_platform_error(
    db: RunDatabase,
    run_id: str,
    exc: Exception,
    from_state: State | None = None,
) -> None:
    """End the run for a platform error. Never raises, so exc stays the error shown."""
    reason = f"platform error {type(exc).__name__}: {exc}"
    try:
        db.fail_run(run_id, reason, from_state=from_state)
    except Exception:
        logger.exception(f"run {run_id}: could not save the failure: {reason!r}")


def _advance(
    state: State,
    db: RunDatabase,
    handler: Handler,
    run: RunContext,
    max_budget_usd: float,
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
) -> str:
    """Do one state's work: check the budget, run the handler, save what happened.

    The run's heartbeat is saved while the handler works (heartbeat.py).

    Returns:
        The node to route to, or END to stop this branch.
    """
    spent = db.spent_usd(run.run_id)
    if spent >= max_budget_usd:
        reason = f"hit the budget (spent {spent:.4f}, max_budget_usd={max_budget_usd})"
        db.fail_run(run.run_id, reason, from_state=state)
        return END
    skipped = _skip_for_existing_adapter(state, run)
    if skipped is not None:
        # No handler ran, so there is no handler_runs row and nothing was spent.
        return _save(db, run.run_id, state, skipped)
    started_at = datetime.now(UTC)  # The wall clock moves are stamped on, for person_wait_s.
    started = time.perf_counter()
    with beating(db, run.run_id, heartbeat_interval_s):
        step = _run_handler(state, handler, run)
    elapsed_s = time.perf_counter() - started
    # Saved before the move: the time and money were spent even if it is refused.
    db.record_handler_run(run.run_id, state, elapsed_s, step.usage, started_at=started_at)
    return _save(db, run.run_id, state, _follow_decision(state, step, run.decision))


def _should_run(
    db: RunDatabase,
    run_id: str,
    state: State,
) -> bool:
    """Whether this node should call its handler now. False ends this branch quietly.

    No when the run ended or is no longer in the state (a duplicate entry is
    harmless), when a join has only one branch there so far, and when a waiting
    state has no decision yet: the run then stays in that state until
    record_decision and resume_run.
    """
    if state not in db.active_states(run_id):
        return False
    if db.branches_in(run_id, state) < BRANCHES_JOINED.get(state, 1):
        return False
    if state in WAITING_STATES and db.decision_for(run_id, state) is None:
        logger.info(f"run {run_id}: waiting in {state} for a decision")
        return False
    return True


def _make_node(
    state: State,
    db: RunDatabase,
    handler: Handler,
    max_budget_usd: float,
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
) -> Any:
    """Build the graph node for one state."""

    def node(
        graph_state: _GraphState,
    ) -> dict[str, Any]:
        run_id = graph_state["run_id"]
        try:
            if not _should_run(db, run_id, state):
                return {"next": {state.value: END}}
            run = _context(db, run_id, graph_state["request"], state, max_budget_usd)
            moved = _advance(state, db, handler, run, max_budget_usd, heartbeat_interval_s)
            return {"next": {state.value: moved}}
        except Exception as exc:
            _record_platform_error(db, run_id, exc, from_state=state)
            raise

    return node


def _make_configured_node(
    db: RunDatabase,
) -> Any:
    """Build the CONFIGURED node, which starts both branches."""

    def node(
        graph_state: _GraphState,
    ) -> dict[str, Any]:
        run_id = graph_state["run_id"]
        try:
            db.start_branches(run_id)
        except RunFinishedError:
            # Cancelled first. The next nodes see the terminal row and stop.
            logger.info(f"run {run_id}: ended before its branches started")
        except Exception as exc:
            _record_platform_error(db, run_id, exc, from_state=State.CONFIGURED)
            raise
        return {}

    return node


def _check_handlers(
    handlers: dict[State, Handler],
) -> None:
    """Raise unless there is exactly one callable handler per state that needs one."""
    missing = STATES_WITH_HANDLERS - handlers.keys()
    extra = handlers.keys() - STATES_WITH_HANDLERS
    if missing or extra:
        raise ValueError(f"handlers missing for {sorted(missing)}, not allowed for {sorted(extra)}")
    not_callable = sorted(state for state, handler in handlers.items() if not callable(handler))
    if not_callable:
        raise ValueError(f"handlers are not callable for {not_callable}")


def build_graph(
    db: RunDatabase,
    handlers: dict[State, Handler],
    max_budget_usd: float = MAX_BUDGET_USD,
    entry_states: list[State] | None = None,
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
) -> Any:
    """Build the compiled graph for the state machine.

    Args:
        db: Where every move is saved.
        handlers: One handler per state in STATES_WITH_HANDLERS.
        max_budget_usd: No handler starts once the run has spent this much.
        entry_states: Where the graph starts. None means REQUEST, for a new run.
            To resume, pass the states the run is in now: each one starts a branch.
        heartbeat_interval_s: Seconds between the heartbeats saved while a handler works.

    Returns:
        The compiled LangGraph graph. get_graph().draw_mermaid() draws it.

    Raises:
        ValueError: If a handler is missing, extra, or not callable.
    """
    _check_handlers(handlers)
    graph = StateGraph(_GraphState)
    graph.add_node(State.CONFIGURED.value, _make_configured_node(db))
    for state, handler in handlers.items():
        # The join waits for every branch, then runs once (plan section 4).
        graph.add_node(
            state.value,
            _make_node(state, db, handler, max_budget_usd, heartbeat_interval_s),
            defer=state in BRANCHES_JOINED,
        )

    if entry_states is None:
        graph.add_edge(START, State.REQUEST.value)
    else:
        names = [state.value for state in entry_states]
        graph.add_conditional_edges(START, lambda graph_state: names, names)
    graph.add_edge(State.CONFIGURED.value, State.PREFLIGHT.value)
    graph.add_edge(State.CONFIGURED.value, State.SUITE_CHECK.value)
    for state in handlers:
        targets = [s.value for s in LEGAL_TRANSITIONS[state] if s not in TERMINAL_STATES]
        graph.add_conditional_edges(
            state.value,
            lambda graph_state, name=state.value: graph_state["next"][name],
            [*targets, END],
        )
    return graph.compile()


def _save_cost_report(
    db: RunDatabase,
    run_id: str,
    runs_dir: Path,
) -> None:
    """Write the run's cost file. A failure is logged and never changes how the run ended."""
    try:
        path = write_cost_report(db, run_id, runs_dir / run_id)
    except Exception:
        logger.exception(f"run {run_id}: could not write the cost report to {runs_dir / run_id}")
        return
    logger.info(f"run {run_id}: cost report saved to {path}")


def _log_and_save(
    db: RunDatabase,
    run_id: str,
    runs_dir: Path | None,
) -> None:
    """Log the run's summary and write its cost file. Never raises.

    It runs for every way a run can end, including a platform error, so a failure
    here is logged and must not hide the error that ended the run.
    """
    try:
        logger.info(f"run {run_id}: {db.measurements(run_id).summary()}")
    except Exception:
        logger.exception(f"run {run_id}: could not log the summary")
    if runs_dir is not None:
        _save_cost_report(db, run_id, runs_dir)


def _check_limits(
    max_steps: int,
    max_budget_usd: float,
) -> None:
    """Raise ValueError unless both limits are in range."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be at least 1, got {max_steps}")
    if not math.isfinite(max_budget_usd) or max_budget_usd < 0:
        raise ValueError(f"max_budget_usd must be at least 0, got {max_budget_usd}")


def _outcome(
    db: RunDatabase,
    run_id: str,
) -> Transition:
    """The move that ended the run, or, if it is waiting, its latest move into a waiting state."""
    ended = db.terminal_state(run_id)
    if ended is not None:
        return ended
    waiting = db.waiting_states(run_id)
    return next(move for move in reversed(db.transitions(run_id)) if move.to_state in waiting)


def _drive(
    graph: Any,
    start: _GraphState,
    db: RunDatabase,
    max_steps: int,
    runs_dir: Path | None,
) -> Transition:
    """Run the graph until the run ends or stops at a person's step; save its cost file."""
    run_id = start["run_id"]
    try:
        try:
            graph.invoke(start, {"recursion_limit": max_steps})
        except GraphRecursionError:
            db.fail_run(run_id, f"hit the step limit (max_steps={max_steps})")
        except Exception as exc:
            _record_platform_error(db, run_id, exc)
            raise
        if not db.waiting_states(run_id):
            # Does nothing if the run already ended.
            db.fail_run(run_id, "graph stopped before a terminal state")
    finally:
        # However it stopped. Never replaces an error.
        _log_and_save(db, run_id, runs_dir)
    return _outcome(db, run_id)


def run_request(
    request: str,
    db: RunDatabase,
    handlers: dict[State, Handler] | None = None,
    max_steps: int = MAX_STEPS,
    max_budget_usd: float = MAX_BUDGET_USD,
    guardrail: Guardrail = rule_guardrail,
    runs_dir: Path | None = None,
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
) -> Transition:
    """Take one request through the state machine until it ends or needs a person.

    The request guardrail runs first, on every run: a refused request ends in
    REJECTED before the REQUEST handler runs. To run without it, pass
    allow_everything explicitly. Then the config the REQUEST handler chooses is
    checked against what the request names (request_reader): a request naming
    another model, workflow, adapter or thinking setting ends in REJECTED.

    A run stops at AWAITING_APPROVAL, NEEDS_REVIEW and REPORT_READY until a
    person's decision is saved (RunDatabase.record_decision). It then waits in
    the database, and resume_run continues it.

    Args:
        request: The developer's request.
        db: Where the run and every move are saved.
        handlers: One handler per state. Defaults to the stubs.
        max_steps: Hard ceiling on graph steps. A run that hits it ends in FAILED.
        max_budget_usd: Hard ceiling on spend, checked before each handler. A run
            that reaches it ends in FAILED. The handler that crosses the line
            finishes, so a run can overshoot by that handler's cost.
        guardrail: Checks the request before the REQUEST handler runs.
            Defaults to rule_guardrail.
        runs_dir: If given, the cost and latency record is written to
            runs_dir/<run_id>/cost_and_latency.json whenever this returns,
            whether the run ended or is waiting (then ended_in is null, and the
            file is overwritten when the run later stops again). It is also
            written after a platform error. A failure to write it is logged,
            and the run still ends the same way. If None, no file is written.
        heartbeat_interval_s: Seconds between the heartbeats saved while a handler
            works, so a run whose process died can be told from one still working.

    Returns:
        The move that ended the run, or, if the run is waiting for a person,
        its latest move into a waiting state: read to_state to tell which, and
        run_id to find the full record in db.

    Raises:
        ValueError: If a limit is out of range, or the handlers are incomplete.
    """
    _check_limits(max_steps, max_budget_usd)
    handlers = dict(stub_handlers() if handlers is None else handlers)
    if State.REQUEST in handlers:
        checked = read_then_check(handlers[State.REQUEST])
        handlers[State.REQUEST] = guard_request(checked, guardrail)
    graph = build_graph(db, handlers, max_budget_usd, heartbeat_interval_s=heartbeat_interval_s)
    run_id = db.create_run(request)
    start: _GraphState = {"run_id": run_id, "request": request, "next": {}}
    return _drive(graph, start, db, max_steps, runs_dir)


def _check_resumable(
    db: RunDatabase,
    run_id: str,
) -> None:
    """Raise unless the run is waiting and at least one waiting state has its decision."""
    if db.terminal_state(run_id) is not None:
        raise RunFinishedError(f"run {run_id} already ended")
    waiting = db.waiting_states(run_id)
    if not waiting:
        raise ResumeRefusedError(f"run {run_id} is not waiting for a person")
    if all(db.decision_for(run_id, state) is None for state in waiting):
        raise ResumeRefusedError(f"run {run_id} is waiting in {waiting}, with no decision saved")


def resume_run(
    run_id: str,
    db: RunDatabase,
    handlers: dict[State, Handler] | None = None,
    max_steps: int = MAX_STEPS,
    max_budget_usd: float = MAX_BUDGET_USD,
    runs_dir: Path | None = None,
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
) -> Transition:
    """Continue a run that stopped at a person's step, after a decision was saved.

    The graph starts again from every state the run is in, so a waiting state
    with no decision stays put and the others carry on. The request guardrail
    does not run again. Spend already made counts toward max_budget_usd, but
    max_steps counts only the steps of this call.

    Args:
        run_id: The waiting run.
        db: The database the run is saved in.
        handlers: One handler per state. Defaults to the stubs. Pass the same
            ones the run started with.
        max_steps: Hard ceiling on graph steps in this call.
        max_budget_usd: Hard ceiling on the run's total spend so far and from now on.
        runs_dir: Where to write the cost file, as in run_request.
        heartbeat_interval_s: Seconds between heartbeats, as in run_request.

    Returns:
        As run_request: the move that ended the run, or its latest move into a
        waiting state if it stopped at another person's step.

    Raises:
        RunNotFoundError: If the run does not exist.
        RunFinishedError: If the run already ended.
        ResumeRefusedError: If the run is not waiting, or no waiting state has a decision.
        ValueError: If a limit is out of range, or the handlers are incomplete.
    """
    _check_limits(max_steps, max_budget_usd)
    _check_resumable(db, run_id)
    handlers = dict(stub_handlers() if handlers is None else handlers)
    graph = build_graph(
        db,
        handlers,
        max_budget_usd,
        entry_states=db.active_states(run_id),
        heartbeat_interval_s=heartbeat_interval_s,
    )
    request = db.request_for(run_id)
    start: _GraphState = {"run_id": run_id, "request": request, "next": {}}
    return _drive(graph, start, db, max_steps, runs_dir)
