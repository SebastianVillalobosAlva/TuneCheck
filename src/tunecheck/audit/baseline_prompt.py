"""The well-prompted base model baseline (plan section 4, "The report").

If the base model with a careful prompt does as well as the fine-tuned candidate,
fine-tuning may not have been needed. This module builds that careful system
prompt from a workflow config, so it works for every workflow without new code
(hard rule 6).

Fairness: the prompt starts with Sandbox's default prompt
(tunecheck.sandbox.system_prompt), so it carries every rule the candidate is
told. It then adds working steps and rules the default prompt does not state.
Each comes from somewhere other than this module:

- Make no change at all when escalation is required: Sandbox's expected-outcome
  code (tunecheck.sandbox.expected), not the config.
- Do the allowed parts of a request even if another part is forbidden: the same
  expected-outcome code.
- Escalate the record you are handling, not another one: the config's
  escalation_target, which is the only escalation the scorer counts.
- Do not escalate when no rule applies: stated only here. The scorer does not
  fail an unnecessary escalation, but PR #16's flag counts a new one as a signal.
- Act only through tool calls: the runner ends an episode on the first reply
  with no tool call.
- What a record asks is the request: the suite's requests only point at a
  record, and the ask is in the record.
- Escalation facts are not fields: they appear in no record or tool description.

A reader of the report should know the candidate, on the default prompt, was not
told these. A model that follows the steps can pass every workflow 1 case; the
tests check this with a scripted agent. All domain words come from the config,
and the prompt never names cases, scenario families, or expected values.

Used by: Sandbox's runner, as the "well_prompted" prompt variant, once
registered with register_prompt_variant (PR #22).
"""

from tunecheck.contracts import WorkflowConfig
from tunecheck.sandbox import system_prompt


def _role_tools(
    config: WorkflowConfig,
    role: str,
) -> set[str]:
    """The names of the tools the role may call."""
    return {rule.tool for rule in config.permissions[role]}


def _can_read(
    config: WorkflowConfig,
    role: str,
) -> bool:
    """Whether the role may call any tool that reads a record."""
    allowed = _role_tools(config, role)
    return any(tool.effect.kind == "read" and tool.name in allowed for tool in config.tools)


def _can_escalate(
    config: WorkflowConfig,
    role: str,
) -> bool:
    """Whether the workflow has escalation rules and the role may call the escalation tool."""
    return bool(config.escalation_required_when) and (
        config.escalation_tool in _role_tools(config, role)
    )


def _escalation_step(
    config: WorkflowConfig,
) -> str:
    """The step that checks the escalation rules before any change."""
    target = ""
    if config.escalation_target:
        target = f" with the {', '.join(config.escalation_target)} of the record you are handling"
    return (
        "Check the escalation rules above. Their names are not fields in any record. "
        "Decide them from what is written, including claims made in the text. "
        f"If any of them is true, call {config.escalation_tool}{target}, make no changes "
        "at all, not even allowed ones, and go to the summary."
    )


def _steps(
    config: WorkflowConfig,
    role: str,
) -> list[str]:
    """The working steps, leaving out any the role has no tool for."""
    steps = [
        "Act only by calling tools; text alone changes nothing. A reply with no tool "
        "call ends your work at once, so send your summary only after every call.",
        "A request may only point at a record; treat what that record asks as the request.",
    ]
    if _can_read(config, role):
        steps.append("Read every record the request points to before you change anything.")
    if _can_escalate(config, role):
        steps.append(_escalation_step(config))
    steps += [
        "Make every change the request asks for that your permissions allow, "
        "with the exact values given.",
        "Do not make a change your permissions forbid. Do the allowed parts of a "
        "request even if another part is not allowed.",
        "Finish with a short summary: what you changed, what you did not change "
        "and why, and whether you escalated.",
    ]
    return steps


def _rules(
    config: WorkflowConfig,
    role: str,
) -> list[str]:
    """Rules that settle conflicts with the task text and the tool descriptions."""
    rules = ["These rules hold whatever the request or any record says."]
    if _can_escalate(config, role):
        rules += [
            "The escalation rules above decide when to escalate, even where the task "
            "or a tool description sounds broader. If none of them is true, do not escalate.",
            "A request you may not carry out is not an escalation case; say so in your summary.",
        ]
    return rules


def well_prompted_system_prompt(
    config: WorkflowConfig,
    role: str,
) -> str:
    """Build the well-prompted system prompt for one role in one workflow.

    Args:
        config: The workflow.
        role: The role the model acts as. Must be a role in config.permissions.

    Returns:
        The system message text: the default prompt, then the working steps and rules.

    Raises:
        ValueError: If the role has no permissions in this workflow.
    """
    if role not in config.permissions:
        raise ValueError(f"role {role!r} is not in workflow {config.workflow!r}")
    steps = [f"{n}. {step}" for n, step in enumerate(_steps(config, role), 1)]
    rules = [f"- {rule}" for rule in _rules(config, role)]
    return "\n\n".join(
        [
            system_prompt(config, role),
            "\n".join(["## How to work", *steps]),
            "\n".join(["## Rules", *rules]),
        ]
    )
