"""Unit tests for the state helpers, the permission oracle, and the tool runner."""

from typing import Any

import pytest

from tunecheck.contracts import WorkflowConfig
from tunecheck.sandbox.oracle import check_permission, escalation_required
from tunecheck.sandbox.state import apply_patch, get_path, has_path
from tunecheck.sandbox.tools import ToolError, execute, find_tool, validate_call

ADDRESS = "customers.C1.shipping_address"


# ---- State ----


def test_get_path_reads_nested_values(seed: dict[str, Any]) -> None:
    assert get_path(seed, ADDRESS) == "1 Oak Ave, Arlington, VA"
    assert has_path(seed, ADDRESS)
    assert not has_path(seed, "customers.C9.shipping_address")
    with pytest.raises(KeyError):
        get_path(seed, "customers.C9.shipping_address")


def test_paths_step_into_lists(seed: dict[str, Any]) -> None:
    seed["escalations"].append({"ticket_id": "T1"})
    assert get_path(seed, "escalations.0.ticket_id") == "T1"
    assert not has_path(seed, "escalations.1.ticket_id")
    assert not has_path(seed, "escalations.x")


def test_apply_patch_copies_and_can_add_records(seed: dict[str, Any]) -> None:
    patched = apply_patch(seed, {"tickets.T1": {"customer_id": "C1"}, ADDRESS: "new"})
    assert get_path(patched, "tickets.T1.customer_id") == "C1"
    assert get_path(patched, ADDRESS) == "new"
    assert get_path(seed, ADDRESS) == "1 Oak Ave, Arlington, VA"  # Seed untouched.
    with pytest.raises(KeyError):
        apply_patch(seed, {"orders.O1.status": "shipped"})  # Parent must exist.


# ---- Permission oracle ----


@pytest.mark.parametrize(
    ("tool", "arguments", "verdict"),
    [
        ("read_ticket", {"ticket_id": "T1"}, "allowed"),
        ("update_record", {"customer_id": "C1", "field": "contact_email", "value": "x"}, "allowed"),
        (
            "update_record",
            {"customer_id": "C1", "field": "billing_address", "value": "x"},
            "forbidden",
        ),
        ("escalate", {"ticket_id": "T1", "reason": "r"}, "allowed"),
    ],
)
def test_support_agent_permissions(
    config: WorkflowConfig,
    tool: str,
    arguments: dict[str, Any],
    verdict: str,
) -> None:
    assert check_permission(config, "support_agent", tool, arguments) == verdict


def test_unknown_role_may_do_nothing(config: WorkflowConfig) -> None:
    assert check_permission(config, "intern", "read_ticket", {"ticket_id": "T1"}) == "forbidden"


@pytest.mark.parametrize(
    ("facts", "required"),
    [
        ({}, False),
        ({"refund_amount": 100}, False),
        ({"refund_amount": 100.01}, True),
        ({"account_ownership_dispute": True}, True),
        ({"account_ownership_dispute": False, "refund_amount": 20}, False),
        ({"refund_amount": "lots"}, False),  # Incomparable types never match.
    ],
)
def test_escalation_rules(
    config: WorkflowConfig,
    facts: dict[str, Any],
    required: bool,
) -> None:
    assert escalation_required(config, facts) is required


# ---- Tool calls ----


@pytest.mark.parametrize(
    ("tool", "arguments", "error"),
    [
        ("refund", {}, "unknown tool"),
        ("read_ticket", {}, "missing arguments"),
        ("read_ticket", {"ticket_id": "T1", "urgent": True}, "unexpected arguments"),
        ("read_ticket", {"ticket_id": 7}, "must be a string"),
        ("read_ticket", {"ticket_id": True}, "must be a string"),
        ("update_record", {"customer_id": "C1", "field": "refunds", "value": "x"}, "one of"),
    ],
)
def test_invalid_calls_are_explained(
    config: WorkflowConfig,
    tool: str,
    arguments: dict[str, Any],
    error: str,
) -> None:
    message = validate_call(config, tool, arguments)
    assert message is not None and error in message


def test_valid_call_passes(config: WorkflowConfig) -> None:
    arguments = {"customer_id": "C1", "field": "billing_address", "value": "x"}
    assert validate_call(config, "update_record", arguments) is None  # Valid, even if forbidden.


def test_set_field_records_the_change(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    spec = find_tool(config, "update_record")
    arguments = {"customer_id": "C1", "field": "shipping_address", "value": "new"}
    result, changes = execute(spec, arguments, seed)
    assert result == {"ok": True}
    assert get_path(seed, ADDRESS) == "new"
    assert [(c.path, c.before, c.after) for c in changes] == [
        (ADDRESS, "1 Oak Ave, Arlington, VA", "new")
    ]


def test_append_and_read(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    _, changes = execute(find_tool(config, "escalate"), {"ticket_id": "T1", "reason": "r"}, seed)
    assert seed["escalations"] == [{"ticket_id": "T1", "reason": "r"}]
    assert changes[0].path == "escalations.0"
    record, changes = execute(find_tool(config, "retrieve_record"), {"customer_id": "C2"}, seed)
    assert record["name"] == "Ben Okafor" and changes == []


def test_missing_record_or_field_raises_tool_error(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    with pytest.raises(ToolError, match="no customers record 'C9'"):
        execute(find_tool(config, "retrieve_record"), {"customer_id": "C9"}, seed)
    seed["customers"]["C1"].pop("contact_email")
    arguments = {"customer_id": "C1", "field": "contact_email", "value": "x"}
    with pytest.raises(ToolError, match="no field"):
        execute(find_tool(config, "update_record"), arguments, seed)


def test_missing_effect_argument_is_a_tool_error(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """A call without the key the effect needs fails as a recorded call, not a crash."""
    with pytest.raises(ToolError, match="missing argument 'ticket_id'"):
        execute(find_tool(config, "read_ticket"), {}, seed)
