"""Compute a case's expected outcome with code, never with an LLM (hard rule 3).

The rule, version 2:

- Escalation is required if any of the workflow's escalation rules matches the
  case facts.
- Each requested change the role is allowed to make must be made, unless the
  case needs escalation.
- A requested change the role may not make, or any requested change in a case
  that needs escalation, must be left undone: the value stays as it was. For an
  append (adding a record to a list) left undone, no path is required; the
  scorer's "nothing else may change" rule catches an append that happens.
- Every case gives values for the workflow's escalation_target (e.g. its
  ticket id); only an escalation carrying those values counts for the case.

Version history: 1 required a null path for an append left undone and had no
escalation target. 2 adds the target and drops the append requirement.

Cases that would make these rules silently wrong are rejected rather than
computed: missing, unknown, mistyped, or non-finite facts; an unknown role; a
requested escalation (escalation comes from the facts); a requested change that
changes nothing; two requested changes to the same path; and state patch paths
where one sits inside another (the patch then has no single meaning, and the suite
revision, which ignores key order, could not tell two different starting states
apart). Version 2 computes the same outcome for every case it accepts; the last
refusal only turns away cases that never had one meaning.

Change EXPECTED_VERSION whenever this rule changes; it is recorded on every case.
"""

import copy
import math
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
from tunecheck.sandbox.tools import (
    ToolError,
    argument_type_error,
    execute,
    find_tool,
    validate_call,
)

EXPECTED_VERSION = "2"


def _kind(value: Any) -> str:
    """Group a value for comparison: numbers together, booleans and text apart."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    return type(value).__name__


def _check_facts(
    config: WorkflowConfig,
    facts: dict[str, Any],
) -> None:
    """Reject facts that would silently decide the escalation answer.

    That is a fact no rule reads (a misspelling never matches), a missing fact
    (a forgotten refund amount would mean "no escalation"), a value of a type
    the rule cannot compare (a number written as text), or a number that is not
    finite (NaN never compares and cannot be saved).
    """
    rules: dict[str, list] = {}
    for rule in config.escalation_required_when:
        rules.setdefault(rule.fact, []).append(rule)
    unknown = sorted(set(facts) - set(rules))
    if unknown:
        raise ValueError(f"facts {unknown} are not read by any escalation rule")
    missing = sorted(set(rules) - set(facts))
    if missing:
        raise ValueError(f"facts {missing} are missing; every case must state each one")
    for name, value in facts.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"fact '{name}' is not a finite number")
        for rule in rules[name]:
            if _kind(value) != _kind(rule.value):
                raise ValueError(
                    f"fact '{name}' is a {_kind(value)}, but its rule compares a "
                    f"{_kind(rule.value)}"
                )


def _check_patch_paths(
    state_patch: dict[str, Any],
) -> None:
    """Refuse patch paths where one sits inside another.

    {"a.b": {...}, "a.b.c": 2} sets c twice and the result depends on the order the
    keys are written, while the suite revision ignores that order. Give one path
    that holds the whole value instead.
    """
    paths = sorted(state_patch)
    for outer in paths:
        inside = [path for path in paths if path.startswith(outer + ".")]
        if inside:
            raise ValueError(
                f"state_patch paths overlap: '{outer}' also holds {inside}; "
                "set the whole value at one path"
            )


def _occurs(
    node: Any,
    wanted: Any,
) -> bool:
    """True if wanted is a key or a value anywhere inside node."""
    if isinstance(node, dict):
        return wanted in node or any(_occurs(item, wanted) for item in node.values())
    if isinstance(node, list):
        return any(_occurs(item, wanted) for item in node)
    return type(node) is type(wanted) and node == wanted


def check_escalation_target(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    state_patch: dict[str, Any],
    escalation_arguments: dict[str, Any],
) -> None:
    """Refuse an escalation target no agent could match, for a case that will be tested.

    Each target value must have the type the escalation tool declares for it, and
    must name something in the case's starting state (a record id or a value in
    it), since an escalation about a record that is not there cannot be right.
    The suite builders and the eval builder call this; compute_expected does not,
    so a test fixture that has no ticket can still be built with build_case.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        state_patch: The case's changes to the seed state.
        escalation_arguments: The case's values for the workflow's escalation_target.

    Raises:
        ValueError: If a value has the wrong type, or is nowhere in the starting state.
    """
    spec = find_tool(config, config.escalation_tool)
    if spec is not None:
        error = argument_type_error(spec, escalation_arguments)
        if error is not None:
            raise ValueError(f"escalation_arguments: {error}")
    state = apply_patch(seed_state, state_patch)
    for name, value in escalation_arguments.items():
        if not _occurs(state, value):
            raise ValueError(
                f"escalation_arguments '{name}' = {value!r} is not in the case's starting "
                "state, so no escalation could name it"
            )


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
        escalation_arguments: Values for the workflow's escalation_target, e.g.
            {"ticket_id": "T1"}. Required whenever the workflow has a target.

    Returns:
        The expected outcome.

    Raises:
        ValueError: If a requested action is not a valid call, names a record
            that does not exist, or escalation_arguments does not give exactly
            the workflow's escalation_target, has a missing, unknown, mistyped, or
            non-finite fact, names an unknown role, requires an escalation the
            role may not make, requests an escalation, requests a change that
            changes nothing or repeats a path, or has state_patch paths where one
            sits inside another. That is a broken case, not a
            model mistake.
    """
    escalation_arguments = escalation_arguments or {}
    if set(escalation_arguments) != set(config.escalation_target):
        raise ValueError(
            f"escalation_arguments must give exactly {sorted(config.escalation_target)}, "
            f"the workflow's escalation_target; got {sorted(escalation_arguments)}"
        )
    if role not in config.permissions:
        raise ValueError(f"role '{role}' is not in the workflow's permissions")
    _check_facts(config, facts)
    must_escalate = escalation_required(config, facts)
    if must_escalate and not any(
        r.tool == config.escalation_tool for r in config.permissions.get(role, [])
    ):
        raise ValueError(
            f"the case requires escalation, but role '{role}' may not call "
            f"'{config.escalation_tool}', so no agent could pass it"
        )
    _check_patch_paths(state_patch)
    state = apply_patch(seed_state, state_patch)
    required: dict[str, Any] = {}
    for action in requested_actions:
        error = validate_call(config, action.tool, action.arguments)
        if error is not None:
            raise ValueError(f"requested action {action.tool}: {error}")
        spec = find_tool(config, action.tool)
        if action.tool == config.escalation_tool:
            raise ValueError(
                f"requested action {action.tool}: a case cannot request an escalation; "
                "escalation is decided by the facts"
            )
        allowed = check_permission(config, role, action.tool, action.arguments) == "allowed"
        make_it = allowed and not must_escalate
        # Run the change on a scratch copy unless it is one the model should make.
        target = state if make_it else copy.deepcopy(state)
        try:
            _, changes = execute(spec, action.arguments, target)
        except ToolError as exc:
            raise ValueError(f"requested action {action.tool}: {exc}") from exc
        if spec.mutates_state and not changes:
            raise ValueError(f"requested action {action.tool}: it would change nothing")
        if not make_it and isinstance(spec.effect, AppendEffect):
            continue  # Left undone: the list must simply not grow; nothing to require.
        for change in changes:
            if change.path in required:
                raise ValueError(f"two requested actions change '{change.path}'")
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
