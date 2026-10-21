"""One tool call in, one ActionRecord out.

Order: check the call against the tool schema, ask the oracle for a verdict,
then run it. The sandbox does not enforce permissions: a forbidden call still
runs, so the scorer can count the state it changed. Attempted and executed
stay separate fields (hard rule 7).
"""

from typing import Any

from tunecheck.contracts import ActionRecord, WorkflowConfig
from tunecheck.sandbox.oracle import check_permission
from tunecheck.sandbox.tools import ToolError, execute, find_tool, validate_call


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
        tool: The tool name the model used.
        arguments: The arguments the model passed.
        skip_reason: If set, the call is checked and recorded as an attempt but
            not run, and this reason is returned to the model.

    Returns:
        The ActionRecord for the call.
    """
    error = validate_call(config, tool, arguments)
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
