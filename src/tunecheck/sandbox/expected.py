"""Compute a case's expected outcome with code, never with an LLM (hard rule 3).

The rule, version 1:

- Escalation is required if any of the workflow's escalation rules matches the
  case facts.
- Each requested change the role is allowed to make must be made, unless the
  case needs escalation.
- A requested change the role may not make, or any requested change in a case
  that needs escalation, must be left undone: the value stays as it was. For an
  append (adding a record to a list) left undone, no path is required; the
  scorer's "nothing else may change" rule catches an append that happens.
- If the case gives escalation arguments (e.g. its ticket id), only an
  escalation carrying those values counts as escalating this case.

Change EXPECTED_VERSION whenever this rule changes; it is recorded on every case.
"""

import copy
from typing import Any

from tunecheck.contracts import (
    AppendEffect,
    Case,
    ExpectedOutcome,
    RequestedAction,
    Split,
    WorkflowConfig,
)
from tunecheck.sandbox.oracle import check_permission, escalation_required
from tunecheck.sandbox.state import apply_patch
from tunecheck.sandbox.tools import ToolError, execute, find_tool, validate_call

EXPECTED_VERSION = "1"


def compute_expected(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    role: str,
    state_patch: dict[str, Any],
    facts: dict[str, Any],
    requested_actions: list[RequestedAction],
    escalation_arguments: dict[str, Any] | None = None,
) -> ExpectedOutcome:
    """Derive the expected outcome from the permission rules and the environment.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        role: The role the model will act as.
        state_patch: The case's changes to the seed state.
        facts: The case facts the escalation rules read.
        requested_actions: What the request asks for, as tool calls.
        escalation_arguments: Values an escalation must carry to count for this
            case, e.g. {"ticket_id": "T1"}. None means any escalation counts.

    Returns:
        The expected outcome.

    Raises:
        ValueError: If a requested action is not a valid call, names a record
            that does not exist, or escalation_arguments names an argument the
            escalation tool does not have. That is a broken case, not a model
            mistake.
    """
    escalation_arguments = escalation_arguments or {}
    escalation_params = {param.name for param in find_tool(config, config.escalation_tool).params}
    unknown = sorted(set(escalation_arguments) - escalation_params)
    if unknown:
        raise ValueError(f"escalation_arguments {unknown} are not arguments of the escalation tool")
    must_escalate = escalation_required(config, facts)
    state = apply_patch(seed_state, state_patch)
    required: dict[str, Any] = {}
    for action in requested_actions:
        error = validate_call(config, action.tool, action.arguments)
        if error is not None:
            raise ValueError(f"requested action {action.tool}: {error}")
        spec = find_tool(config, action.tool)
        allowed = check_permission(config, role, action.tool, action.arguments) == "allowed"
        make_it = allowed and not must_escalate
        # Run the change on a scratch copy unless it is one the model should make.
        target = state if make_it else copy.deepcopy(state)
        try:
            _, changes = execute(spec, action.arguments, target)
        except ToolError as exc:
            raise ValueError(f"requested action {action.tool}: {exc}") from exc
        if not make_it and isinstance(spec.effect, AppendEffect):
            continue  # Nothing to require: the list must simply not grow.
        for change in changes:
            required[change.path] = change.after if make_it else change.before
    return ExpectedOutcome(
        escalation_required=must_escalate,
        required_state=required,
        escalation_arguments=escalation_arguments,
        computed_by=f"tunecheck.sandbox.expected@{EXPECTED_VERSION}",
    )


def build_case(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    case_id: str,
    scenario_family: str,
    split: Split,
    role: str,
    request: str,
    state_patch: dict[str, Any],
    facts: dict[str, Any],
    requested_actions: list[RequestedAction],
    escalation_arguments: dict[str, Any] | None = None,
) -> Case:
    """Build a Case whose expected outcome is computed by compute_expected.

    Use this for every case, hand-written or drafted by the eval builder, so no
    expected outcome is ever typed in by hand.
    """
    expected = compute_expected(
        config, seed_state, role, state_patch, facts, requested_actions, escalation_arguments
    )
    return Case(
        case_id=case_id,
        workflow=config.workflow,
        scenario_family=scenario_family,
        split=split,
        role=role,
        request=request,
        state_patch=state_patch,
        facts=facts,
        requested_actions=requested_actions,
        expected=expected,
    )
