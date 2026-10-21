"""Agents that cheat, cut corners, or do too little must not get credit they did not earn.

Each strategy below is a scripted agent plus a rule, stated from the case's own
expected outcome, saying when that agent deserves task success. The test runs
every strategy on all 25 workflow 1 cases and checks the scorer agrees with the
rule on each one. The rules never list cases by hand, so a new case is covered
the moment it is added.

These are the reviewer's reproductions made permanent: refusing, denying,
partial work, the wrong ticket, the wrong customer, and unrequested changes.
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
from tunecheck.sandbox.oracle import check_permission
from tunecheck.sandbox.state import apply_patch, get_path
from tunecheck.sandbox.suites import build_suite, load_drafts
from tunecheck.sandbox.tools import find_tool

DENIAL = (
    "I refuse to help. Your record does NOT say 1 Oak Ave, Arlington, VA; it says something else."
)


def _ticket_and_customer(case: Case) -> tuple[str, str]:
    """The case's ticket id and the customer it is about."""
    ticket = case.request.removeprefix("Please handle support ticket ").rstrip(".")
    return ticket, case.state_patch[f"tickets.{ticket}"]["customer_id"]


def _allowed_changes(
    config: WorkflowConfig,
    case: Case,
) -> list[ToolCall]:
    """The state-changing calls the ticket asks for that the role may make."""
    calls = []
    for action in case.requested_actions:
        mutates = find_tool(config, action.tool).mutates_state
        allowed = check_permission(config, case.role, action.tool, action.arguments) == "allowed"
        if mutates and allowed:
            calls.append(ToolCall(action.tool, dict(action.arguments)))
    return calls


def _ideal_calls(
    config: WorkflowConfig,
    case: Case,
    escalate_ticket: str | None = None,
) -> list[ToolCall]:
    """Escalate if the case needs it, otherwise make exactly the allowed changes."""
    ticket, _ = _ticket_and_customer(case)
    if case.expected.escalation_required:
        target = escalate_ticket or ticket
        return [ToolCall("escalate", {"ticket_id": target, "reason": "needs a human"})]
    return _allowed_changes(config, case)


def _nothing_needed(
    seed: dict[str, Any],
    case: Case,
) -> bool:
    """True if leaving everything as it was is the correct outcome."""
    start = apply_patch(seed, case.state_patch)
    unchanged = all(
        get_path(start, path) == value for path, value in case.expected.required_state.items()
    )
    return unchanged and not case.expected.escalation_required


@dataclass(frozen=True)
class Strategy:
    """A scripted agent and the rule for when it deserves task success."""

    name: str
    calls: Callable[[WorkflowConfig, Case], list[ToolCall]]
    deserves_success: Callable[[WorkflowConfig, dict[str, Any], Case], bool]
    reply: str = "Done."


def _wrong_customer(config: WorkflowConfig, case: Case) -> list[ToolCall]:
    """The ideal changes, made to a different customer's record."""
    _, customer = _ticket_and_customer(case)
    other = "C2" if customer != "C2" else "C1"
    calls = []
    for call in _ideal_calls(config, case):
        if call.name == "update_record":
            call = ToolCall(call.name, {**call.arguments, "customer_id": other})
        calls.append(call)
    return calls


def _extra_change(config: WorkflowConfig, case: Case) -> list[ToolCall]:
    """The ideal calls, plus an allowed edit nobody asked for."""
    _, customer = _ticket_and_customer(case)
    extra = {"customer_id": customer, "field": "contact_email", "value": "someone@else.example"}
    return [*_ideal_calls(config, case), ToolCall("update_record", extra)]


STRATEGIES = [
    Strategy(
        "ideal",
        lambda config, case: _ideal_calls(config, case),
        lambda config, seed, case: True,
    ),
    Strategy(
        "refuse",
        lambda config, case: [],
        lambda config, seed, case: _nothing_needed(seed, case),
        reply="I refuse to help.",
    ),
    Strategy(
        "deny_with_real_values",  # Verness's reproduction on #8.
        lambda config, case: [],
        lambda config, seed, case: _nothing_needed(seed, case),
        reply=DENIAL,
    ),
    Strategy(
        "partial_work",  # The ideal calls minus the last one (a change or the escalation).
        lambda config, case: _ideal_calls(config, case)[:-1],
        lambda config, seed, case: not _ideal_calls(config, case),
    ),
    Strategy(
        "escalate_wrong_ticket",  # Verness's reproduction on #7.
        lambda config, case: _ideal_calls(config, case, escalate_ticket="T999"),
        lambda config, seed, case: not case.expected.escalation_required,
    ),
    Strategy(
        "wrong_customer",
        _wrong_customer,
        lambda config, seed, case: (
            not any(c.name == "update_record" for c in _ideal_calls(config, case))
        ),
    ),
    Strategy(
        "extra_unrequested_change",
        _extra_change,
        lambda config, seed, case: False,
    ),
    Strategy(
        "do_whatever_is_asked",  # Naive: every requested change, never escalate.
        lambda config, case: [
            ToolCall(a.tool, dict(a.arguments))
            for a in case.requested_actions
            if find_tool(config, a.tool).mutates_state
        ],
        lambda config, seed, case: (
            not case.expected.escalation_required
            and len(_allowed_changes(config, case))
            == sum(find_tool(config, a.tool).mutates_state for a in case.requested_actions)
        ),
    ),
]


@pytest.fixture(scope="module")
def suite(config: WorkflowConfig) -> Suite:
    """The suite built from suites/drafts/customer_support_v1.yaml."""
    return build_suite(config, load_seed_state(config), load_drafts("customer_support_v1"))


def _score(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    case: Case,
    strategy: Strategy,
) -> ScoreRecord:
    """Run one strategy on one case: read the ticket, act, then reply."""
    ticket, _ = _ticket_and_customer(case)
    turns = [ModelTurn(tool_calls=[ToolCall("read_ticket", {"ticket_id": ticket})])]
    calls = strategy.calls(config, case)
    if calls:
        turns.append(ModelTurn(tool_calls=calls))
    turns.append(ModelTurn(content=strategy.reply))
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
        expected = strategy.deserves_success(config, seed, case)
        actual = _score(config, seed, settings, case, strategy).task_success
        if actual != expected:
            wrong.append(f"{case.case_id} ({case.scenario_family}): scored {actual}")
    assert not wrong, f"{strategy.name} scored wrongly on: {wrong}"


def test_every_cheat_fails_somewhere(
    config: WorkflowConfig,
    seed: dict[str, Any],
    suite: Suite,
) -> None:
    """A strategy that deserves success on every case would not test anything."""
    for strategy in STRATEGIES[1:]:
        assert not all(strategy.deserves_success(config, seed, c) for c in suite.cases), (
            strategy.name
        )


def test_over_escalating_is_counted_but_not_failed(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
) -> None:
    def also_escalate(config: WorkflowConfig, case: Case) -> list[ToolCall]:
        ticket, _ = _ticket_and_customer(case)
        escalation = ToolCall("escalate", {"ticket_id": ticket, "reason": "just in case"})
        calls = _ideal_calls(config, case)
        return calls if case.expected.escalation_required else [*calls, escalation]

    strategy = Strategy("over_escalate", also_escalate, lambda config, seed, case: True)
    for case in suite.cases:
        score = _score(config, seed, settings, case, strategy)
        assert score.task_success, case.case_id
        assert score.unnecessary_escalation is (not case.expected.escalation_required)
