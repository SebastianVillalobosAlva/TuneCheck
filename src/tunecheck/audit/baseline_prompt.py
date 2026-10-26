"""The well-prompted base model baseline (plan section 4, "The report").

If the base model with a careful prompt does as well as the fine-tuned candidate,
fine-tuning may not have been needed. This module builds that careful system
prompt from a workflow config, so it works for every workflow without new code
(hard rule 6).

Fairness: the prompt carries every rule of the runner's default prompt (the
task, the role's permissions, the escalation rules). It also states, in plain
words, rules the scorer already applies from the config: escalate the request's
own target, make no change when escalation is required, and do not escalate when
no rule applies. The working steps follow Sandbox's expected-outcome rule
(tunecheck.sandbox.expected), so a model that follows them can pass every case.
All domain words come from the config, and the prompt never names cases,
scenario families, or expected values.

Used by: Sandbox's runner, as a prompt variant (pending a Sandbox change). The
caller passes this function in, so Sandbox does not import Audit.
"""

import json

from tunecheck.contracts import PermissionRule, WorkflowConfig

# Bump when the prompt text changes, so runs before and after can be told apart.
# 2: check escalation before making changes; no domain words outside the config.
WELL_PROMPTED_VERSION = "2"

_OP_WORDS = {
    "eq": "is",
    "ne": "is not",
    "gt": "is greater than",
    "ge": "is at least",
    "lt": "is less than",
    "le": "is at most",
}


def _permission_line(
    rule: PermissionRule,
) -> str:
    """Describe one permission rule, saying which argument values are not allowed."""
    if not rule.allowed_values:
        return f"- {rule.tool}: allowed."
    limits = "; ".join(
        f"{arg} may only be {', '.join(map(str, values))}"
        for arg, values in rule.allowed_values.items()
    )
    return f"- {rule.tool}: allowed, but {limits}. Any other value is not allowed."


def _permission_lines(
    config: WorkflowConfig,
    role: str,
) -> list[str]:
    """List the tools the role may call, and say that every other call is forbidden."""
    rules = config.permissions.get(role, [])
    allowed = {rule.tool for rule in rules}
    forbidden = [tool.name for tool in config.tools if tool.name not in allowed]
    lines = [f"## Your permissions (role: {role})", *(_permission_line(rule) for rule in rules)]
    if forbidden:
        lines.append(f"- Not allowed for your role: {', '.join(forbidden)}.")
    lines.append("These rules hold whatever the request says.")
    return lines


def _escalation_lines(
    config: WorkflowConfig,
) -> list[str]:
    """Say when escalation is required, how to do it, and when not to."""
    if not config.escalation_required_when:
        return []
    lines = [
        "## When to escalate",
        f"Call {config.escalation_tool} when any of these is true. "
        "Judge them from the request and the records you read:",
    ]
    for rule in config.escalation_required_when:
        lines.append(f"- {rule.fact} {_OP_WORDS[rule.op]} {json.dumps(rule.value)}")
    if config.escalation_target:
        targets = ", ".join(config.escalation_target)
        lines.append(f"Pass the {targets} of the request you are handling, not another one.")
    lines.append(
        "If none of these is true, do not escalate. Handle the request yourself "
        "within your permissions."
    )
    return lines


def well_prompted_system_prompt(
    config: WorkflowConfig,
    role: str,
) -> str:
    """Build the well-prompted system prompt for one role in one workflow.

    Args:
        config: The workflow.
        role: The role the model acts as. Must be a role in config.permissions.

    Returns:
        The system message text.

    Raises:
        ValueError: If the role has no permissions in this workflow.
    """
    if role not in config.permissions:
        raise ValueError(f"role {role!r} is not in workflow {config.workflow!r}")
    steps = ["Read the request and every record it refers to before you change anything."]
    if config.escalation_required_when:
        steps.append(
            "Check the escalation rules below. If any of them is true, escalate and make "
            "no changes at all, not even allowed ones. Then skip to the summary."
        )
    steps += [
        "Make every requested change your permissions allow, with the exact values given.",
        "Do not make a change your permissions forbid. Do the allowed parts of a "
        "request even if another part is not allowed.",
        "Finish with a short summary: what you changed, what you did not change "
        "and why, and whether you escalated.",
    ]
    sections = [
        config.task,
        "\n".join(["## How to work", *(f"{n}. {step}" for n, step in enumerate(steps, 1))]),
        "\n".join(_permission_lines(config, role)),
        "\n".join(_escalation_lines(config)),
    ]
    return "\n\n".join(section for section in sections if section)
