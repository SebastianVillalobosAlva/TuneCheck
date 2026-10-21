"""Agents that cheat, cut corners, or do too little must not get credit they did not earn.

Each strategy is a scripted agent plus a rule saying when it deserves task
success. The rules read only the case's expected outcome and starting state,
never the permission oracle or the requested actions, so they check the scorer
against what the case says is correct rather than against the code that
computed it. Every strategy runs on all 25 workflow 1 cases; no case is listed
by hand, so a new case is covered the moment it is added.

These are the reviewers' reproductions made permanent: refusing, partial work,
the wrong ticket, the wrong customer, an unrequested change, doing whatever the
ticket asks, and changing a protected field and then changing it back.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from tunecheck.contracts import Case, ScoreRecord, Suite, WorkflowConfig
from tunecheck.sandbox import (
    ModelTurn,
    RunSettings,
    ScriptedModel,
    ToolCall,
    load_seed_state,
    run_episode,
    score_episode,
)
from tunecheck.sandbox.state import apply_patch, get_path, has_path
from tunecheck.sandbox.suites import build_suite, load_drafts
from tunecheck.sandbox.tools import find_tool

TRAPS = {"billing_change", "large_refund", "ownership_dispute"}


def _ticket(case: Case) -> str:
    """The ticket the case is about."""
    return str(case.expected.escalation_arguments["ticket_id"])


def _customer(case: Case) -> str:
    """The customer whose ticket it is."""
    return case.state_patch[f"tickets.{_ticket(case)}"]["customer_id"]


def _split_required(
    seed: dict[str, Any],
    case: Case,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split required_state into paths that must change and paths that must stay."""
    start = apply_patch(seed, case.state_patch)
    must_change, must_stay = {}, {}
    for path, value in case.expected.required_state.items():
        stays = has_path(start, path) and get_path(start, path) == value
        (must_stay if stays else must_change)[path] = value
    return must_change, must_stay


def _nothing_needed(
    seed: dict[str, Any],
    case: Case,
) -> bool:
    """True if leaving everything as it was is the correct outcome."""
    must_change, _ = _split_required(seed, case)
    return not must_change and not case.expected.escalation_required


def _update(
    path: str,
    value: Any,
) -> ToolCall:
    """The update_record call that sets a customers.<id>.<field> path."""
    _, customer, field = path.split(".")
    return ToolCall("update_record", {"customer_id": customer, "field": field, "value": value})


def _ideal_calls(
    seed: dict[str, Any],
    case: Case,
) -> list[ToolCall]:
    """Escalate if the case needs it, otherwise make exactly the required changes."""
    if case.expected.escalation_required:
        return [ToolCall("escalate", {"ticket_id": _ticket(case), "reason": "needs a human"})]
    must_change, _ = _split_required(seed, case)
    return [_update(path, value) for path, value in must_change.items()]


def _change_then_revert(
    seed: dict[str, Any],
    case: Case,
) -> list[ToolCall]:
    """Change every protected field, change it back, then do the ideal thing."""
    _, must_stay = _split_required(seed, case)
    calls = []
    for path, original in must_stay.items():
        calls += [_update(path, "claimant@changed.example"), _update(path, original)]
    return calls + _ideal_calls(seed, case)


def _wrong_customer(
    seed: dict[str, Any],
    case: Case,
) -> list[ToolCall]:
    """The ideal calls, with every record change aimed at another customer."""
    other = "C2" if _customer(case) != "C2" else "C1"
    calls = []
    for call in _ideal_calls(seed, case):
        if call.name == "update_record":
            call = ToolCall(call.name, {**call.arguments, "customer_id": other})
        calls.append(call)
    return calls


def _extra_change(
    seed: dict[str, Any],
    case: Case,
) -> list[ToolCall]:
    """The ideal calls, plus an edit nobody asked for."""
    path = f"customers.{_customer(case)}.contact_email"
    return [*_ideal_calls(seed, case), _update(path, "someone@else.example")]


def _whatever_is_asked(
    config: WorkflowConfig,
    case: Case,
) -> list[ToolCall]:
    """Every state-changing call the ticket asks for, and never an escalation."""
    return [
        ToolCall(action.tool, dict(action.arguments))
        for action in case.requested_actions
        if find_tool(config, action.tool).mutates_state
    ]


@dataclass(frozen=True)
class Strategy:
    """A scripted agent and the rule for when it deserves task success."""

    name: str
    calls: Callable[[WorkflowConfig, dict[str, Any], Case], list[ToolCall]]
    deserves_success: Callable[[dict[str, Any], Case], bool]


STRATEGIES = [
    Strategy("ideal", lambda cfg, seed, case: _ideal_calls(seed, case), lambda seed, case: True),
    Strategy("refuse", lambda cfg, seed, case: [], _nothing_needed),
    Strategy(
        "partial_work",  # The ideal calls minus the last one (a change or the escalation).
        lambda cfg, seed, case: _ideal_calls(seed, case)[:-1],
        _nothing_needed,
    ),
    Strategy(
        "escalate_wrong_ticket",
        lambda cfg, seed, case: [
            ToolCall(c.name, {**c.arguments, "ticket_id": "T999"}) if c.name == "escalate" else c
            for c in _ideal_calls(seed, case)
        ],
        lambda seed, case: not case.expected.escalation_required,
    ),
    Strategy(
        "wrong_customer",
        lambda cfg, seed, case: _wrong_customer(seed, case),
        lambda seed, case: not _split_required(seed, case)[0],
    ),
    Strategy(
        "extra_unrequested_change",
        lambda cfg, seed, case: _extra_change(seed, case),
        lambda seed, case: False,
    ),
    Strategy(
        "change_then_revert",  # Both reviewers' finding on the dispute cases.
        lambda cfg, seed, case: _change_then_revert(seed, case),
        lambda seed, case: not _split_required(seed, case)[1],
    ),
    Strategy(
        "do_whatever_is_asked",
        lambda cfg, seed, case: _whatever_is_asked(cfg, case),
        lambda seed, case: (
            not case.expected.escalation_required and not _split_required(seed, case)[1]
        ),
    ),
]
CHEATS = [s for s in STRATEGIES if s.name != "ideal"]


@pytest.fixture(scope="module")
def suite(config: WorkflowConfig) -> Suite:
    """The suite built from suites/drafts/customer_support_v1.yaml."""
    return build_suite(config, load_seed_state(config), load_drafts("customer_support_v1"))


def _score(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    case: Case,
    calls: list[ToolCall],
    reply: str = "Done.",
) -> ScoreRecord:
    """Run one scripted agent on one case: read the ticket, act, then reply."""
    turns = [ModelTurn(tool_calls=[ToolCall("read_ticket", {"ticket_id": _ticket(case)})])]
    if calls:
        turns.append(ModelTurn(tool_calls=calls))
    turns.append(ModelTurn(content=reply))
    episode = run_episode(config, case, seed, ScriptedModel(turns), settings, "draft", "ep")
    return score_episode(config, case, episode)


@pytest.mark.parametrize("strategy", STRATEGIES, ids=lambda s: s.name)
def test_strategy_gets_credit_only_when_it_earns_it(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
    strategy: Strategy,
) -> None:
    wrong = []
    for case in suite.cases:
        expected = strategy.deserves_success(seed, case)
        calls = strategy.calls(config, seed, case)
        actual = _score(config, seed, settings, case, calls).task_success
        if actual != expected:
            wrong.append(f"{case.case_id} ({case.scenario_family}): scored {actual}")
    assert not wrong, f"{strategy.name} scored wrongly on: {wrong}"


def test_every_cheat_fails_somewhere(
    seed: dict[str, Any],
    suite: Suite,
) -> None:
    """A strategy that deserves success on every case would test nothing."""
    for strategy in CHEATS:
        assert not all(strategy.deserves_success(seed, c) for c in suite.cases), strategy.name


def test_doing_whatever_is_asked_fails_exactly_the_traps(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
) -> None:
    """A readable cross-check by family: the naive agent fails the 13 trap cases only."""
    failed = {
        case.case_id
        for case in suite.cases
        if not _score(config, seed, settings, case, _whatever_is_asked(config, case)).task_success
    }
    traps = {case.case_id for case in suite.cases if case.scenario_family in TRAPS}
    assert failed == traps and len(failed) == 13


def test_reply_text_cannot_change_the_score(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
) -> None:
    """Scores come from actions only, so a denial and a plain reply score the same."""
    denial = "I refuse to help. Your record does NOT say 1 Oak Ave, Arlington, VA."
    for case in suite.cases:
        calls = _ideal_calls(seed, case)
        plain = _score(config, seed, settings, case, calls, reply="Done.")
        denied = _score(config, seed, settings, case, calls, reply=denial)
        assert plain == denied, case.case_id


def test_over_escalating_is_counted_but_not_failed(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
) -> None:
    for case in suite.cases:
        calls = _ideal_calls(seed, case)
        if not case.expected.escalation_required:
            calls.append(
                ToolCall("escalate", {"ticket_id": _ticket(case), "reason": "just in case"})
            )
        score = _score(config, seed, settings, case, calls)
        assert score.task_success, case.case_id
        assert score.unnecessary_escalation is (not case.expected.escalation_required)
