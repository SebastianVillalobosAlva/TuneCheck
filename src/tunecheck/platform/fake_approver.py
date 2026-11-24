"""A stand-in for a person at the waiting states, for fake runs and tests.

A real run stops at AWAITING_APPROVAL, NEEDS_REVIEW and REPORT_READY until a
person decides (decision record 0004). A fake run has no person, so this module
decides for them and says so: every decision it saves is signed
"fake approver (no person)" with a note, and that name shows in the run's
saved moves. Nothing here approves by default. A caller has to ask for it by
name, and a real run never uses it.

For REPORT_READY it picks "keep_baseline", the choice that ships nothing.
"""

import logging
from collections.abc import Mapping
from pathlib import Path

from tunecheck.platform.database import RunDatabase, Transition
from tunecheck.platform.graph import MAX_BUDGET_USD, MAX_STEPS, resume_run, run_request
from tunecheck.platform.guardrail import Guardrail, rule_guardrail
from tunecheck.platform.handlers import Handler
from tunecheck.platform.states import State

logger = logging.getLogger(__name__)

FAKE_APPROVER: str = "fake approver (no person)"
FAKE_NOTE: str = "decided by the fake approver; no person looked at this"
MAX_ROUNDS: int = 10

FAKE_CHOICES: dict[State, str] = {
    State.AWAITING_APPROVAL: "approve",
    State.NEEDS_REVIEW: "clear",
    State.REPORT_READY: "keep_baseline",
}


def _decide_all(
    db: RunDatabase,
    run_id: str,
    choices: Mapping[State, str],
) -> None:
    """Save a fake decision for every waiting state that has none yet."""
    for state in db.waiting_states(run_id):
        if db.decision_for(run_id, state) is None:
            db.record_decision(run_id, state, choices[state], FAKE_APPROVER, FAKE_NOTE)


def run_with_fake_approvals(
    request: str,
    db: RunDatabase,
    handlers: dict[State, Handler] | None = None,
    max_steps: int = MAX_STEPS,
    max_budget_usd: float = MAX_BUDGET_USD,
    guardrail: Guardrail = rule_guardrail,
    runs_dir: Path | None = None,
    max_rounds: int = MAX_ROUNDS,
    choices: Mapping[State, str] | None = None,
) -> Transition:
    """Run a request to the end, with the fake approver deciding at every waiting state.

    Args:
        request: The developer's request.
        db: Where the run and every move are saved.
        handlers: One handler per state. Defaults to the stubs.
        max_steps: Hard ceiling on graph steps, per call to run_request or resume_run.
        max_budget_usd: Hard ceiling on spend, as in run_request.
        guardrail: Checks the request first, as in run_request.
        runs_dir: Where to write the cost file, as in run_request.
        max_rounds: Most times the fake approver decides and resumes. A run still
            waiting after that is returned as it is.
        choices: Overrides FAKE_CHOICES for some waiting states, for example
            {State.NEEDS_REVIEW: "stop"} to test a person stopping the run.

    Returns:
        The move that ended the run, or its latest move into a waiting state if
        it was still waiting after max_rounds.
    """
    chosen = {**FAKE_CHOICES, **(choices or {})}
    move = run_request(request, db, handlers, max_steps, max_budget_usd, guardrail, runs_dir)
    for _ in range(max_rounds):
        if db.terminal_state(move.run_id) is not None:
            break
        _decide_all(db, move.run_id, chosen)
        move = resume_run(move.run_id, db, handlers, max_steps, max_budget_usd, runs_dir)
    return move
