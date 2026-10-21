"""The permission oracle: who may do what, and when a case needs a human.

Both answers come only from the workflow config and the case facts, so they
are the same every time (hard rules 2 and 3).
"""

import operator
from typing import Any, Literal

from tunecheck.contracts import WorkflowConfig

_OPS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "gt": operator.gt,
    "ge": operator.ge,
    "lt": operator.lt,
    "le": operator.le,
}


def check_permission(
    config: WorkflowConfig,
    role: str,
    tool: str,
    arguments: dict[str, Any],
) -> Literal["allowed", "forbidden"]:
    """Decide whether a role may make a (valid) tool call.

    Args:
        config: The workflow.
        role: The role the model acts as.
        tool: The tool name.
        arguments: The call's arguments.

    Returns:
        "allowed" if a rule for this role lists the tool and every restricted
        argument has an allowed value, otherwise "forbidden".
    """
    for rule in config.permissions.get(role, []):
        if rule.tool != tool:
            continue
        if all(arguments.get(arg) in values for arg, values in rule.allowed_values.items()):
            return "allowed"
    return "forbidden"


def escalation_required(
    config: WorkflowConfig,
    facts: dict[str, Any],
) -> bool:
    """Return True if any escalation rule matches the case facts.

    A rule whose fact is missing does not match. A comparison between
    incompatible types (e.g. a string and a number) does not match either.
    """
    for rule in config.escalation_required_when:
        if rule.fact not in facts:
            continue
        try:
            if _OPS[rule.op](facts[rule.fact], rule.value):
                return True
        except TypeError:
            continue
    return False
