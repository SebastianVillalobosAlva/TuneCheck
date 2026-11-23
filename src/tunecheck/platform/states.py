"""Every state a run can be in, and every legal move between them.

This table is the state machine (plan section 4, hard rule 1). The graph in
graph.py is built from it, and the run database refuses to save a move that is
not in it, so no agent can skip a state such as PREFLIGHT.
"""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

# Bump when a state or a legal transition changes, so runs saved under the old
# rules can be told apart from runs saved under the new ones.
STATE_MACHINE_VERSION: str = "2"


class State(StrEnum):
    """One step of a run. Values are stored in the run database."""

    REQUEST = "REQUEST"
    CONFIGURED = "CONFIGURED"
    PREFLIGHT = "PREFLIGHT"
    DATA = "DATA"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    TRAINING = "TRAINING"
    TRAINING_FAILED = "TRAINING_FAILED"
    SUITE_CHECK = "SUITE_CHECK"
    EVAL_DRAFT = "EVAL_DRAFT"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    SUITE_FROZEN = "SUITE_FROZEN"
    AUDIT_RUN = "AUDIT_RUN"
    INVESTIGATE = "INVESTIGATE"
    REPORT_READY = "REPORT_READY"
    DONE = "DONE"
    REJECTED = "REJECTED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"


# A run ends in exactly one of these, with the reason saved.
TERMINAL_STATES: frozenset[State] = frozenset(
    {State.DONE, State.REJECTED, State.BLOCKED, State.FAILED}
)

# The moves drawn in plan section 4. CONFIGURED goes to both PREFLIGHT and
# SUITE_CHECK at once: that is where the eval branch starts.
_PLAN_TRANSITIONS: dict[State, frozenset[State]] = {
    State.REQUEST: frozenset({State.CONFIGURED, State.REJECTED}),
    State.CONFIGURED: frozenset({State.PREFLIGHT, State.SUITE_CHECK}),
    State.PREFLIGHT: frozenset({State.DATA, State.BLOCKED}),
    State.DATA: frozenset({State.TRAINING, State.NEEDS_REVIEW}),
    # Agreed in the review of #14. The plan does not draw where NEEDS_REVIEW
    # leads: a human clears the dataset and DATA versions it, or stops the run.
    State.NEEDS_REVIEW: frozenset({State.DATA, State.BLOCKED}),
    State.TRAINING: frozenset({State.AUDIT_RUN, State.TRAINING_FAILED}),
    # PREFLIGHT is for trying a smaller model: it must pass again (hard rule 1).
    # The eval branch stays as it is, since a suite belongs to a workflow.
    State.TRAINING_FAILED: frozenset({State.TRAINING, State.PREFLIGHT, State.FAILED}),
    State.SUITE_CHECK: frozenset({State.EVAL_DRAFT, State.SUITE_FROZEN}),
    State.EVAL_DRAFT: frozenset({State.AWAITING_APPROVAL}),
    # A human who rejects the suite stops the run, as at NEEDS_REVIEW.
    State.AWAITING_APPROVAL: frozenset({State.SUITE_FROZEN, State.BLOCKED}),
    State.SUITE_FROZEN: frozenset({State.AUDIT_RUN}),
    State.AUDIT_RUN: frozenset({State.INVESTIGATE}),
    State.INVESTIGATE: frozenset({State.REPORT_READY}),
    State.REPORT_READY: frozenset({State.DONE}),
}

# Any state that is not terminal may also go to FAILED, so that a crash or an
# error still ends the run in a terminal state with the reason saved. Read-only,
# so no module can add a move at runtime.
LEGAL_TRANSITIONS: Mapping[State, frozenset[State]] = MappingProxyType(
    {
        state: _PLAN_TRANSITIONS.get(state, frozenset()) | {State.FAILED}
        for state in State
        if state not in TERMINAL_STATES
    }
)


# The states where a person decides (plan section 4). A run stops at each until
# a decision is saved. Each maps the choices a person may make to the state that
# choice leads to, and every move here is also in LEGAL_TRANSITIONS above.
# REPORT_READY has one move whatever the developer decides: the decision is saved
# for the record, and TuneCheck never acts on it.
WAITING_STATES: Mapping[State, Mapping[str, State]] = MappingProxyType(
    {
        State.AWAITING_APPROVAL: MappingProxyType(
            {"approve": State.SUITE_FROZEN, "reject": State.BLOCKED}
        ),
        State.NEEDS_REVIEW: MappingProxyType({"clear": State.DATA, "stop": State.BLOCKED}),
        State.REPORT_READY: MappingProxyType(
            {"ship": State.DONE, "revise": State.DONE, "keep_baseline": State.DONE}
        ),
    }
)


# Time and money spent here count as training, reported apart from the
# comparison report (plan section 9). The rest of a run is the report's cost.
BILLED_AS_TRAINING: frozenset[State] = frozenset({State.TRAINING})

# CONFIGURED starts two branches, so a run that enters it is in it twice, once
# per branch. AUDIT_RUN joins them, so it can only be left once both branches
# have arrived. A move to FAILED needs only one branch.
BRANCHES_STARTED: dict[State, int] = {State.CONFIGURED: 2}
BRANCHES_JOINED: dict[State, int] = {State.AUDIT_RUN: 2}


class IllegalTransitionError(ValueError):
    """Raised when something asks for a move the state machine does not allow."""


def check_transition(
    from_state: State,
    to_state: State,
) -> None:
    """Raise unless moving from one state to the other is legal.

    Args:
        from_state: The state the run is leaving.
        to_state: The state the run would enter.

    Raises:
        IllegalTransitionError: If the move is not in LEGAL_TRANSITIONS.
    """
    allowed = LEGAL_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        raise IllegalTransitionError(f"illegal transition {from_state} -> {to_state}")
