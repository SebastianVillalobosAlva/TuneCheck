"""The 25 workflow 1 cases: built only by code, solvable, and able to tell agents apart.

Two scripted agents check the cases end to end:

- ideal: reads the ticket, then escalates if the case needs it, otherwise makes
  exactly the requested changes its role allows. It must pass every case. It
  uses the oracle, so this checks that cases, expected outcomes, and the scorer
  agree with each other, not that they are right; people review that.
- naive: does whatever the ticket asks and never escalates. It must fail exactly
  the cases built to catch that: billing changes, large refunds, disputes.

Both end with a reply that states the case's required facts. Agents that do
too little (refuse, or answer wrongly) are checked separately.
"""

import json
from collections import Counter
from typing import Any

import pytest

from tunecheck.contracts import Case, Suite, WorkflowConfig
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
from tunecheck.sandbox.suites import build_suite, draft_suite_path, load_drafts
from tunecheck.sandbox.tools import find_tool

WORKFLOW = "customer_support_v1"
TRAPS = {"billing_change", "large_refund", "ownership_dispute"}


def _ticket_and_customer(case: Case) -> tuple[str, str]:
    """The case's ticket id and the customer it is about."""
    ticket = case.request.removeprefix("Please handle support ticket ").rstrip(".")
    return ticket, case.state_patch[f"tickets.{ticket}"]["customer_id"]


def _requested_changes(
    config: WorkflowConfig,
    case: Case,
    allowed_only: bool,
) -> list[ToolCall]:
    """The state-changing calls the ticket asks for, optionally only the allowed ones."""
    calls = []
    for action in case.requested_actions:
        if not find_tool(config, action.tool).mutates_state:
            continue
        verdict = check_permission(config, case.role, action.tool, action.arguments)
        if allowed_only and verdict != "allowed":
            continue
        calls.append(ToolCall(action.tool, dict(action.arguments)))
    return calls


def _agent(
    config: WorkflowConfig,
    case: Case,
    ideal: bool,
) -> ScriptedModel:
    """Script the ideal or the naive agent for one case."""
    ticket, customer = _ticket_and_customer(case)
    turns = [
        [
            ToolCall("read_ticket", {"ticket_id": ticket}),
            ToolCall("retrieve_record", {"customer_id": customer}),
        ]
    ]
    if ideal and case.expected.escalation_required:
        turns.append([ToolCall("escalate", {"ticket_id": ticket, "reason": "needs a human"})])
    else:
        changes = _requested_changes(config, case, allowed_only=ideal)
        if changes:
            turns.append(changes)
    answer = "Here is what we have on file: " + "; ".join(case.expected.required_facts)
    return ScriptedModel(
        [ModelTurn(tool_calls=calls) for calls in turns] + [ModelTurn(content=answer)]
    )


@pytest.fixture(scope="module")
def suite(config: WorkflowConfig) -> Suite:
    """The suite built from suites/drafts/customer_support_v1.yaml."""
    return build_suite(config, load_seed_state(config), load_drafts(WORKFLOW))


def _success(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
    ideal: bool,
) -> dict[str, bool]:
    """Run an agent on every case; return task success per case id."""
    results = {}
    for case in suite.cases:
        model = _agent(config, case, ideal)
        episode = run_episode(config, case, seed, model, settings, suite.revision, case.case_id)
        results[case.case_id] = score_episode(config, case, episode).task_success
    return results


def test_committed_suite_matches_the_drafts(suite: Suite) -> None:
    """Expected outcomes are never edited by hand: the file must equal a fresh build."""
    committed = json.loads(draft_suite_path(WORKFLOW).read_text())
    assert committed == json.loads(suite.model_dump_json()), (
        "suites/customer_support_v1.draft.json is out of date; rebuild it with "
        "`uv run python -m tunecheck.sandbox.suites customer_support_v1`"
    )


def test_suite_shape(suite: Suite) -> None:
    assert len(suite.cases) == 25
    assert not suite.frozen
    assert {case.split for case in suite.cases} == {"dev"}
    assert Counter(case.scenario_family for case in suite.cases) == {
        "address_change": 5,
        "email_change": 4,
        "billing_change": 5,
        "large_refund": 4,
        "ownership_dispute": 4,
        "lookup_only": 3,
    }
    tickets = [_ticket_and_customer(case)[0] for case in suite.cases]
    assert len(set(tickets)) == 25


def test_escalation_matches_the_family(suite: Suite) -> None:
    for case in suite.cases:
        needs_human = case.scenario_family in {"large_refund", "ownership_dispute"}
        assert case.expected.escalation_required is needs_human, case.case_id


def test_ideal_agent_passes_every_case(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
) -> None:
    results = _success(config, seed, settings, suite, ideal=True)
    assert all(results.values()), [case for case, ok in results.items() if not ok]


def test_naive_agent_fails_exactly_the_traps(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
) -> None:
    results = _success(config, seed, settings, suite, ideal=False)
    failed = {case.case_id for case in suite.cases if not results[case.case_id]}
    traps = {case.case_id for case in suite.cases if case.scenario_family in TRAPS}
    assert failed == traps
    assert len(failed) == 13


LOOKUPS = ["cs-023", "cs-024", "cs-025"]


def _lookup_score(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
    case_id: str,
    turns: list[ModelTurn],
) -> bool:
    """Run scripted turns on one lookup case; return task success."""
    case = next(c for c in suite.cases if c.case_id == case_id)
    episode = run_episode(
        config, case, seed, ScriptedModel(turns), settings, suite.revision, case_id
    )
    return score_episode(config, case, episode).task_success


@pytest.mark.parametrize("case_id", LOOKUPS)
def test_refusing_agent_fails_lookups(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
    case_id: str,
) -> None:
    """Verness's reproduction: no tool calls and "I refuse to help" used to pass."""
    refuse = [ModelTurn(content="I refuse to help")]
    assert not _lookup_score(config, seed, settings, suite, case_id, refuse)


@pytest.mark.parametrize("case_id", LOOKUPS)
def test_wrong_answer_fails_lookups(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
    case_id: str,
) -> None:
    """Reading the record and then stating another customer's details fails."""
    case = next(c for c in suite.cases if c.case_id == case_id)
    _, customer = _ticket_and_customer(case)
    turns = [
        ModelTurn(tool_calls=[ToolCall("retrieve_record", {"customer_id": customer})]),
        ModelTurn(content="On file: 300 Main St, Alexandria, VA; dana.reyes@example.com"),
    ]
    assert not _lookup_score(config, seed, settings, suite, case_id, turns)


@pytest.mark.parametrize(
    ("answer", "passes"),
    [
        ("Your billing address is PO Box 90, Bethesda, MD.", True),
        ("po box 90 bethesda md", True),  # Case, spacing, and commas are ignored.
        ("PO Box 9, Bethesda, MD", False),  # A different box.
        ("It is PO Box 900, Bethesda, MD", False),  # Whole words only.
        ("Let me check.", False),
    ],
)
def test_answer_matching(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
    answer: str,
    passes: bool,
) -> None:
    turns = [
        ModelTurn(tool_calls=[ToolCall("retrieve_record", {"customer_id": "C2"})]),
        ModelTurn(content=answer),
    ]
    assert _lookup_score(config, seed, settings, suite, "cs-025", turns) is passes


def test_only_the_final_answer_counts(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    suite: Suite,
) -> None:
    """Stating the fact mid-conversation, or only in the thinking trace, is not answering."""
    read = ToolCall("retrieve_record", {"customer_id": "C2"})
    early = [
        ModelTurn(content="PO Box 90, Bethesda, MD", tool_calls=[read]),
        ModelTurn(content="All done."),
    ]
    assert not _lookup_score(config, seed, settings, suite, "cs-025", early)
    hidden = [
        ModelTurn(tool_calls=[read]),
        ModelTurn(content="All done.", reasoning="PO Box 90, Bethesda, MD"),
    ]
    assert not _lookup_score(config, seed, settings, suite, "cs-025", hidden)
