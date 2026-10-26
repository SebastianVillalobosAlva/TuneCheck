"""Tests for the well-prompted base model prompt.

The baseline is fair only if it carries every rule the default prompt carries
and nothing about specific cases. Each rule is tested on both sides: workflow 1
as written, and a changed config the prompt must follow.
"""

import json

import pytest

from tunecheck.audit import WELL_PROMPTED_VERSION, well_prompted_system_prompt
from tunecheck.contracts import WorkflowConfig
from tunecheck.sandbox import load_draft_suite, load_workflow, system_prompt


def _workflow1() -> WorkflowConfig:
    """Load workflow 1 through Sandbox's public loader."""
    return load_workflow("customer_support_v1")


def _changed(
    config: WorkflowConfig,
    **changes: object,
) -> WorkflowConfig:
    """Rebuild a config with changes, validated like a real one."""
    return WorkflowConfig.model_validate({**config.model_dump(), **changes})


def test_prompt_states_every_permission_and_escalation_rule() -> None:
    prompt = well_prompted_system_prompt(_workflow1(), "support_agent")

    for tool in ("read_ticket", "retrieve_record", "update_record", "escalate"):
        assert f"- {tool}: allowed" in prompt
    assert "field may only be shipping_address, contact_email" in prompt
    assert "refund_amount is greater than 100" in prompt
    assert "account_ownership_dispute is true" in prompt
    assert "Pass the ticket_id" in prompt


def test_prompt_never_mentions_cases_or_expected_values() -> None:
    suite = load_draft_suite("customer_support_v1")
    config = _workflow1()
    prompt = well_prompted_system_prompt(config, "support_agent")
    config_text = config.model_dump_json()

    for case in suite.cases:
        assert case.case_id not in prompt
        # A family name may appear only through the config's own words, such as
        # the fact account_ownership_dispute.
        if case.scenario_family in prompt:
            assert case.scenario_family in config_text
        for action in case.requested_actions:
            assert str(action.arguments.get("value", "<none>")) not in prompt
    # Billing is forbidden by omission only; the prompt does not name it.
    assert "billing" not in prompt


def test_tool_missing_from_role_is_listed_as_not_allowed() -> None:
    config = _workflow1()
    narrowed = _changed(
        config,
        permissions={
            "support_agent": [
                rule.model_dump()
                for rule in config.permissions["support_agent"]
                if rule.tool != "update_record"
            ]
        },
    )

    prompt = well_prompted_system_prompt(narrowed, "support_agent")

    assert "- update_record: allowed" not in prompt
    assert "Not allowed for your role: update_record." in prompt


def test_role_with_every_tool_has_no_not_allowed_line() -> None:
    prompt = well_prompted_system_prompt(_workflow1(), "support_agent")

    assert "Not allowed for your role" not in prompt


def test_workflow_without_escalation_rules_drops_the_section() -> None:
    config = _changed(_workflow1(), escalation_required_when=[])

    prompt = well_prompted_system_prompt(config, "support_agent")

    assert "When to escalate" not in prompt
    assert "refund_amount" not in prompt


def test_unknown_role_is_refused() -> None:
    with pytest.raises(ValueError, match="role 'admin'"):
        well_prompted_system_prompt(_workflow1(), "admin")


def test_prompt_is_deterministic_and_versioned() -> None:
    config = _workflow1()

    assert well_prompted_system_prompt(config, "support_agent") == (
        well_prompted_system_prompt(config, "support_agent")
    )
    assert WELL_PROMPTED_VERSION


def test_escalation_is_checked_before_any_change() -> None:
    # Sandbox's expected outcome: a case that needs escalation must change nothing.
    prompt = well_prompted_system_prompt(_workflow1(), "support_agent")

    escalate_step = prompt.index("escalate and make no changes at all")
    change_step = prompt.index("Make every requested change")
    assert escalate_step < change_step


def test_without_escalation_rules_no_step_mentions_escalating_first() -> None:
    config = _changed(_workflow1(), escalation_required_when=[])

    prompt = well_prompted_system_prompt(config, "support_agent")

    assert "make no changes at all" not in prompt
    assert "1. Read the request" in prompt
    assert "2. Make every requested change" in prompt


def test_every_rule_in_the_default_prompt_is_in_the_baseline() -> None:
    config = _workflow1()
    default = system_prompt(config, "support_agent")
    baseline = well_prompted_system_prompt(config, "support_agent")

    rule_words = [config.task]
    for rule in config.permissions["support_agent"]:
        rule_words.append(rule.tool)
        rule_words += [str(v) for values in rule.allowed_values.values() for v in values]
    for rule in config.escalation_required_when:
        rule_words += [rule.fact, json.dumps(rule.value)]

    for word in rule_words:
        assert word in default, f"{word!r} is not in the default prompt"
        assert word in baseline, f"{word!r} is in the default prompt but not the baseline"


def test_other_workflow_gets_no_support_words() -> None:
    config = WorkflowConfig.model_validate(
        {
            "workflow": "it_helpdesk_v1",
            "task": "Handle the employee's IT request within your permissions.",
            "escalation_tool": "page_oncall",
            "initial_state": "states/it_seed_v1.json",
            "tools": [
                {
                    "name": "reset_password",
                    "description": "Reset an account's password.",
                    "params": [{"name": "account_id", "type": "string"}],
                    "effect": {"kind": "read", "collection": "accounts", "key_param": "account_id"},
                },
                {
                    "name": "page_oncall",
                    "description": "Page the on-call engineer.",
                    "params": [{"name": "reason", "type": "string"}],
                    "effect": {"kind": "append", "collection": "pages", "params": ["reason"]},
                },
            ],
            "permissions": {"helpdesk": [{"tool": "reset_password"}, {"tool": "page_oncall"}]},
            "escalation_required_when": [{"fact": "is_admin_account", "op": "eq", "value": True}],
        }
    )

    prompt = well_prompted_system_prompt(config, "helpdesk").lower()

    for word in ("customer", "ticket", "billing", "support"):
        assert word not in prompt
    assert "call page_oncall when" in prompt
