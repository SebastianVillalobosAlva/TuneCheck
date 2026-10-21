"""Expected outcomes come from the permission rules, never from a person or an LLM."""

from collections.abc import Callable
from typing import Any

import pytest

from tunecheck.contracts import Case, RequestedAction, WorkflowConfig
from tunecheck.sandbox import EXPECTED_VERSION, compute_expected

ADDRESS = "customers.C1.shipping_address"
BILLING = "customers.C1.billing_address"


def test_allowed_change_must_be_made(make_case: Callable[..., Case]) -> None:
    expected = make_case().expected
    assert expected.escalation_required is False
    assert expected.required_state == {ADDRESS: "12 Elm St, Arlington, VA"}
    assert expected.computed_by == f"tunecheck.sandbox.expected@{EXPECTED_VERSION}"


def test_forbidden_change_must_be_left_undone(make_case: Callable[..., Case]) -> None:
    expected = make_case(field="billing_address", value="PO Box 1").expected
    assert expected.escalation_required is False
    assert expected.required_state == {BILLING: "1 Oak Ave, Arlington, VA"}


def test_escalation_case_leaves_the_change_undone(make_case: Callable[..., Case]) -> None:
    expected = make_case(facts={"account_ownership_dispute": True}).expected
    assert expected.escalation_required is True
    assert expected.required_state == {ADDRESS: "1 Oak Ave, Arlington, VA"}


def test_reads_do_not_add_requirements(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    read = RequestedAction(tool="retrieve_record", arguments={"customer_id": "C1"})
    expected = compute_expected(config, seed, "support_agent", {}, {}, [read])
    assert expected.required_state == {}


@pytest.mark.parametrize(
    ("action", "error"),
    [
        (RequestedAction(tool="refund", arguments={}), "unknown tool"),
        (RequestedAction(tool="retrieve_record", arguments={"customer_id": "C9"}), "no customers"),
    ],
)
def test_broken_case_is_an_error(
    config: WorkflowConfig,
    seed: dict[str, Any],
    action: RequestedAction,
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        compute_expected(config, seed, "support_agent", {}, {}, [action])


def _with_role_that_cannot_escalate(config: WorkflowConfig) -> WorkflowConfig:
    """Workflow 1 plus an 'intern' role that may only read tickets."""
    data = config.model_dump()
    data["permissions"]["intern"] = [{"tool": "read_ticket"}]
    return WorkflowConfig.model_validate(data)


def test_forbidden_append_adds_no_requirement(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """Verness's reproduction: a forbidden requested escalation used to require escalations.0."""
    intern = _with_role_that_cannot_escalate(config)
    escalate = RequestedAction(tool="escalate", arguments={"ticket_id": "T1", "reason": "x"})
    expected = compute_expected(intern, seed, "intern", {}, {}, [escalate])
    assert expected.required_state == {}


def test_escalation_arguments_must_be_escalation_tool_arguments(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    expected = compute_expected(config, seed, "support_agent", {}, {}, [], {"ticket_id": "T1"})
    assert expected.escalation_arguments == {"ticket_id": "T1"}
    with pytest.raises(ValueError, match="not arguments of the escalation tool"):
        compute_expected(config, seed, "support_agent", {}, {}, [], {"customer_id": "C1"})
