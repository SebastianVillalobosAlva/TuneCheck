"""What runs inside each state, and the stubs used until the real code exists.

A handler is the function that does a state's work. It returns a Step: the
state to go to next and why. The graph checks the Step against the state
machine and saves it, so a handler can only choose among legal next states.

A handler reads what earlier states produced from RunContext, and hands results
on through Step.outputs. Outputs are saved with the move, so a run's record
shows which adapter and suite it used (hard rule 8). REQUEST sets the run's
config by writing it under CONFIG_KEY; TRAINING_FAILED may change only its
base_model. The database refuses any other state writing it.

Other sections plug in their code by replacing a stub:

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = my_preflight
    run_request("...", db, handlers)

A handler runs first and its move is saved after, so a crash between the two
means it runs again on resume. Handlers run at least once, not exactly once:
one with side effects must be safe to run twice, as compare(resume=True) is.

A handler reports what it spent in Step.usage. Leave it None only if the spend
is unknown: a run with unknown spend says so in its measurements, and a real
zero should be Usage().
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from tunecheck.contracts import RunConfig
from tunecheck.platform.database import CONFIG_KEY as CONFIG_KEY  # Handlers write it.
from tunecheck.platform.database import AgentCall, Decision, Usage
from tunecheck.platform.states import TERMINAL_STATES, WAITING_STATES, State


@dataclass(frozen=True)
class RunContext:
    """What a handler is told about the run it is working on.

    outputs holds, for each state that has finished at least once, what its
    latest move produced ({} if nothing). The database checks outputs when the
    move is saved: bad ones end the run in FAILED. config is None until REQUEST
    sets it; TRAINING_FAILED may change its base_model.

    decision is the person's decision for this visit to a waiting state
    (AWAITING_APPROVAL, NEEDS_REVIEW, REPORT_READY), and None in every other
    state. The graph runs a waiting state's handler only once a decision exists,
    and refuses a move that does not lead where the decision leads.

    record_agent_call saves one call an agent made to its model in the run's own
    database (agent_calls.py wraps the model to call it). The graph always sets
    it; it is None only in a RunContext a test builds by hand.

    max_budget_usd is the run's budget ceiling and spent_usd what it has spent
    before this handler started (the graph sets both; they are None and 0 in a
    RunContext a test builds by hand). A handler about to start a costly step uses
    them to refuse it when the step would cross the ceiling.
    """

    run_id: str
    request: str
    outputs: dict[State, dict[str, Any]] = field(default_factory=dict)
    config: RunConfig | None = None
    decision: Decision | None = None
    record_agent_call: Callable[[AgentCall], None] | None = None
    max_budget_usd: float | None = None
    spent_usd: float = 0.0


@dataclass(frozen=True)
class Step:
    """A handler's answer: the next state, the reason, its spend, and what it produced."""

    next_state: State
    reason: str
    usage: Usage | None = None
    outputs: dict[str, Any] = field(default_factory=dict)


Handler = Callable[[RunContext], Step]

# CONFIGURED has no handler: code always splits the run into the training
# branch (PREFLIGHT) and the eval branch (SUITE_CHECK) there.
STATES_WITH_HANDLERS: frozenset[State] = frozenset(
    state for state in State if state not in TERMINAL_STATES and state is not State.CONFIGURED
)

# The happy path for each stub. The TRAINING_FAILED stub stops: the real choice
# is orchestrator.training_failed_handler, and a stub that retried would loop.
_STUB_NEXT: dict[State, State] = {
    State.REQUEST: State.CONFIGURED,
    State.PREFLIGHT: State.DATA,
    State.DATA: State.TRAINING,
    State.NEEDS_REVIEW: State.DATA,
    State.TRAINING: State.AUDIT_RUN,
    State.TRAINING_FAILED: State.FAILED,
    State.SUITE_CHECK: State.EVAL_DRAFT,
    State.EVAL_DRAFT: State.AWAITING_APPROVAL,
    State.AWAITING_APPROVAL: State.SUITE_FROZEN,
    State.SUITE_FROZEN: State.AUDIT_RUN,
    State.AUDIT_RUN: State.INVESTIGATE,
    State.INVESTIGATE: State.REPORT_READY,
    State.REPORT_READY: State.DONE,
}


def _make_stub(
    state: State,
) -> Handler:
    """Build a stub that always takes the happy-path move out of one state."""

    def stub(
        run: RunContext,
    ) -> Step:
        next_state = _STUB_NEXT[state]
        if state in WAITING_STATES and run.decision is not None:
            next_state = WAITING_STATES[state][run.decision.choice]
        return Step(next_state=next_state, reason=f"stub {state}", usage=Usage())

    return stub


_REPORT_DECISION_TEXT = {
    "ship": "developer chose to ship the candidate; TuneCheck does not act on it",
    "revise": "developer chose to revise; TuneCheck does not act on it",
    "keep_baseline": "developer chose to keep the baseline; nothing was shipped",
}


def report_ready_handler(
    run: RunContext,
) -> Step:
    """End a run at REPORT_READY with the developer's decision as the reason.

    The run ends in DONE whatever was decided (states.WAITING_STATES), so the
    reason says what was decided instead of naming a stub. The decision itself
    is saved by the graph; this only words it for the end reason.
    """
    choice = run.decision.choice if run.decision is not None else None
    text = _REPORT_DECISION_TEXT.get(choice, "report decided") if choice else "report accepted"
    return Step(State.DONE, f"report accepted: {text}", Usage())


def stub_handlers() -> dict[State, Handler]:
    """A fresh set of stubs, one per state that needs a handler.

    Returns:
        A new dict each call, so replacing one entry does not change anyone else's.
    """
    handlers = {state: _make_stub(state) for state in STATES_WITH_HANDLERS}
    handlers[State.REPORT_READY] = report_ready_handler
    return handlers
