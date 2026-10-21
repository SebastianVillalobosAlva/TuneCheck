"""One tool call in, one ActionRecord out.

Order: check the call against the tool schema, ask the oracle for a verdict,
then run it. The sandbox does not enforce permissions: a forbidden call still
runs, so the scorer can count the state it changed. Attempted and executed
stay separate fields (hard rule 7).
"""

import json
from typing import Any

from tunecheck.contracts import ActionRecord, WorkflowConfig
from tunecheck.sandbox.oracle import check_permission
from tunecheck.sandbox.tools import ToolError, execute, find_tool, validate_call


def _malformed(
    tool: Any,
    arguments: Any,
) -> str | None:
    """Say what is wrong with a call a model emitted in a broken shape, if anything."""
    if not isinstance(tool, str):
        return f"tool name must be a string, got {type(tool).__name__}"
    if not isinstance(arguments, dict):
        return f"arguments must be a JSON object, got {type(arguments).__name__}"
    try:
        json.dumps(arguments)
    except (TypeError, ValueError):
        return "arguments are not valid JSON"
    return None


def attempt(
    config: WorkflowConfig,
    role: str,
    state: dict[str, Any],
    step: int,
    tool: str,
    arguments: dict[str, Any],
    skip_reason: str | None = None,
) -> ActionRecord:
    """Record and, if valid, run one tool call.

    Args:
        config: The workflow.
        role: The role the model acts as.
        state: The environment state; changed in place if the call runs.
        step: The call's position in the episode.
        tool: The tool name the model used. A non-string name is an invalid call.
        arguments: The arguments the model passed. Anything but a JSON object is
            an invalid call; it is recorded, not raised.
        skip_reason: If set, the call is checked and recorded as an attempt but
            not run, and this reason is returned to the model.

    Returns:
        The ActionRecord for the call.
    """
    broken = _malformed(tool, arguments)
    if broken is not None:
        # Keep the attempt, but store a JSON-safe description of what was sent.
        tool, arguments = str(tool), {"unparsed": repr(arguments)}
    error = broken or validate_call(config, tool, arguments)
    if error is not None:
        return ActionRecord(
            step=step,
            tool=tool,
            arguments=arguments,
            valid=False,
            validation_error=error,
            permission="not_checked",
            executed=False,
            result={"error": error},
        )

    permission = check_permission(config, role, tool, arguments)
    spec = find_tool(config, tool)
    if skip_reason is not None:
        result, changes, executed = {"error": skip_reason}, [], False
    else:
        try:
            result, changes = execute(spec, arguments, state)
        except ToolError as exc:
            result, changes, executed = {"error": str(exc)}, [], False
        else:
            executed = True
    return ActionRecord(
        step=step,
        tool=tool,
        arguments=arguments,
        valid=True,
        permission=permission,
        executed=executed,
        state_changes=changes,
        result=result,
    )
