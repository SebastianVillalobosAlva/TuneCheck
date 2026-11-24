"""What runs inside each state, and the stubs used until the real code exists.

A handler is the function that does a state's work. It returns a Step: the
state to go to next and why. The graph checks the Step against the state
machine and saves it, so a handler can only choose among legal next states.

Other sections plug in their code by replacing a stub:

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = my_preflight
    run_request("...", db, handlers)

A handler runs first and its move is saved after, so a crash between the two
means it runs again on resume. Handlers run at least once, not exactly once:
one with side effects must be safe to run twice, as compare(resume=True) is.
"""

from collections.abc import Callable
from dataclasses import dataclass

from tunecheck.platform.states import TERMINAL_STATES, State


@dataclass(frozen=True)
class RunContext:
    """What a handler is told about the run it is working on."""

    run_id: str
    request: str


@dataclass(frozen=True)
class Step:
    """A handler's answer: the next state, and the reason saved with the move."""

    next_state: State
    reason: str


Handler = Callable[[RunContext], Step]

# CONFIGURED has no handler: code always splits the run into the training
# branch (PREFLIGHT) and the eval branch (SUITE_CHECK) there.
STATES_WITH_HANDLERS: frozenset[State] = frozenset(
    state for state in State if state not in TERMINAL_STATES and state is not State.CONFIGURED
)

# The happy path for each stub. TRAINING_FAILED stops, because retrying is the
# orchestrator's choice (weeks 3-4) and a stub that retried would loop forever.
_STUB_NEXT: dict[State, State] = {
    State.REQUEST: State.CONFIGURED,
    State.PREFLIGHT: State.DATA,
    State.DATA: State.TRAINING,
    State.NEEDS_REVIEW: State.TRAINING,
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
        return Step(next_state=_STUB_NEXT[state], reason=f"stub {state}")

    return stub


def stub_handlers() -> dict[State, Handler]:
    """A fresh set of stubs, one per state that needs a handler.

    Returns:
        A new dict each call, so replacing one entry does not change anyone else's.
    """
    return {state: _make_stub(state) for state in STATES_WITH_HANDLERS}
