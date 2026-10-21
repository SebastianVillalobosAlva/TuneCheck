"""WorkflowConfig: the plan's example builds, and broken configs are rejected."""

from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import WorkflowConfig


def test_plan_example_builds(workflow_data: dict[str, Any]) -> None:
    config = WorkflowConfig.model_validate(workflow_data)
    assert config.schema_version == 1
    assert [tool.name for tool in config.tools] == [
        "read_ticket",
        "retrieve_record",
        "update_record",
        "escalate",
    ]
    assert [tool.mutates_state for tool in config.tools] == [False, False, True, True]
    rule = config.permissions["support_agent"][2]
    assert rule.allowed_values == {"field": ["shipping_address", "contact_email"]}
    assert config.escalation_required_when[1].value is True


def test_typo_in_a_field_name_is_rejected(workflow_data: dict[str, Any]) -> None:
    workflow_data["escalation_requird_when"] = workflow_data.pop("escalation_required_when")
    with pytest.raises(ValidationError, match="escalation_requird_when"):
        WorkflowConfig.model_validate(workflow_data)


def test_unknown_schema_version_is_rejected(workflow_data: dict[str, Any]) -> None:
    workflow_data["schema_version"] = 2
    with pytest.raises(ValidationError):
        WorkflowConfig.model_validate(workflow_data)


def test_escalation_tool_must_exist(workflow_data: dict[str, Any]) -> None:
    workflow_data["escalation_tool"] = "call_manager"
    with pytest.raises(ValidationError, match="call_manager"):
        WorkflowConfig.model_validate(workflow_data)


def test_permission_for_unknown_tool_is_rejected(workflow_data: dict[str, Any]) -> None:
    workflow_data["permissions"]["support_agent"].append({"tool": "issue_refund"})
    with pytest.raises(ValidationError, match="issue_refund"):
        WorkflowConfig.model_validate(workflow_data)


def test_restricting_an_unknown_argument_is_rejected(workflow_data: dict[str, Any]) -> None:
    rule = workflow_data["permissions"]["support_agent"][2]
    rule["allowed_values"]["amount"] = [10]
    with pytest.raises(ValidationError, match="amount"):
        WorkflowConfig.model_validate(workflow_data)


def test_duplicate_tool_names_are_rejected(workflow_data: dict[str, Any]) -> None:
    workflow_data["tools"].append(dict(workflow_data["tools"][0]))
    with pytest.raises(ValidationError, match="duplicate tool names"):
        WorkflowConfig.model_validate(workflow_data)


def test_tool_names_must_be_snake_case(workflow_data: dict[str, Any]) -> None:
    workflow_data["tools"][0]["name"] = "Read Ticket"
    with pytest.raises(ValidationError):
        WorkflowConfig.model_validate(workflow_data)


def test_effect_must_use_declared_params(workflow_data: dict[str, Any]) -> None:
    workflow_data["tools"][2]["effect"]["value_param"] = "new_value"
    with pytest.raises(ValidationError, match="new_value"):
        WorkflowConfig.model_validate(workflow_data)


def test_unknown_effect_kind_is_rejected(workflow_data: dict[str, Any]) -> None:
    workflow_data["tools"][0]["effect"] = {"kind": "delete", "collection": "tickets"}
    with pytest.raises(ValidationError):
        WorkflowConfig.model_validate(workflow_data)


def test_effect_arguments_must_be_required(workflow_data: dict[str, Any]) -> None:
    workflow_data["tools"][0]["params"][0]["required"] = False  # read_ticket's ticket_id
    with pytest.raises(ValidationError, match="cannot run without"):
        WorkflowConfig.model_validate(workflow_data)
    workflow_data["tools"][0]["params"][0]["required"] = True
    workflow_data["tools"][3]["params"][1]["required"] = False  # escalate's reason: appended only
    assert WorkflowConfig.model_validate(workflow_data)


def test_escalation_target_must_be_required_escalation_arguments(
    workflow_data: dict[str, Any],
) -> None:
    assert WorkflowConfig.model_validate(workflow_data).escalation_target == ["ticket_id"]
    workflow_data["escalation_target"] = ["customer_id"]  # Not an argument of escalate.
    with pytest.raises(ValidationError, match="escalation_target"):
        WorkflowConfig.model_validate(workflow_data)
    workflow_data["escalation_target"] = ["ticket_id"]
    workflow_data["tools"][3]["params"][0]["required"] = False
    with pytest.raises(ValidationError, match="escalation_target"):
        WorkflowConfig.model_validate(workflow_data)
