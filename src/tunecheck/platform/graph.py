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

LangGraph finishes every node of a step before the next step starts, so the two
branches advance in lock-step: a slow PREFLIGHT delays EVAL_DRAFT. A state's
transition timestamp therefore does not show how long it took.
"""

import logging
import operator
from typing import Annotated, Any, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from tunecheck.platform.database import (
    MoveRefusedError,
    RunDatabase,
    RunFinishedError,
    Transition,
)
from tunecheck.platform.handlers import (
    STATES_WITH_HANDLERS,
    Handler,
    RunContext,
    Step,
    stub_handlers,
)
from tunecheck.platform.states import (
    BRANCHES_JOINED,
    LEGAL_TRANSITIONS,
    TERMINAL_STATES,
    IllegalTransitionError,
    State,
)

logger = logging.getLogger(__name__)

MAX_STEPS: int = 50


class _GraphState(TypedDict):
    """What LangGraph passes between nodes. The database holds the real record.

    next maps each node to where it routes. The two branches write different
    keys, and operator.or_ merges their dicts, so parallel nodes never clash.
    """

    run_id: str
    request: str
    next: Annotated[dict[str, str], operator.or_]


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
    return step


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
        db.record_transition(run_id, state, step.next_state, step.reason)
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


def _make_node(
    state: State,
    db: RunDatabase,
    handler: Handler,
) -> Any:
    """Build the graph node for one state."""

    def node(
        graph_state: _GraphState,
    ) -> dict[str, Any]:
        run_id = graph_state["run_id"]
        if db.terminal_state(run_id) is not None:
            return {"next": {state.value: END}}
        step = _run_handler(state, handler, RunContext(run_id, graph_state["request"]))
        try:
            return {"next": {state.value: _save(db, run_id, state, step)}}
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
) -> Any:
    """Build the compiled graph for the state machine.

    Args:
        db: Where every move is saved.
        handlers: One handler per state in STATES_WITH_HANDLERS.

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
            _make_node(state, db, handler),
            defer=state in BRANCHES_JOINED,
        )

    graph.add_edge(START, State.REQUEST.value)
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


def run_request(
    request: str,
    db: RunDatabase,
    handlers: dict[State, Handler] | None = None,
    max_steps: int = MAX_STEPS,
) -> Transition:
    """Take one request through the state machine until it ends.

    Args:
        request: The developer's request.
        db: Where the run and every move are saved.
        handlers: One handler per state. Defaults to the stubs.
        max_steps: Hard ceiling on graph steps. A run that hits it ends in FAILED.

    Returns:
        The move that ended the run. Its run_id finds the full record in db.

    Raises:
        ValueError: If max_steps is below 1, or the handlers are incomplete.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be at least 1, got {max_steps}")
    if handlers is None:
        handlers = stub_handlers()
    graph = build_graph(db, handlers)
    run_id = db.create_run(request)
    start: _GraphState = {"run_id": run_id, "request": request, "next": {}}
    try:
        graph.invoke(start, {"recursion_limit": max_steps})
    except GraphRecursionError:
        db.fail_run(run_id, f"hit the step limit (max_steps={max_steps})")
    except Exception as exc:
        _record_platform_error(db, run_id, exc)
        raise
    db.fail_run(run_id, "graph stopped before a terminal state")
    return db.terminal_state(run_id)
