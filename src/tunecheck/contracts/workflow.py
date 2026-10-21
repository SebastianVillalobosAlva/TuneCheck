"""WorkflowConfig: one tool-using workflow, defined as data (plan section 3).

A workflow config is what a YAML file in `workflows/` parses into. The sandbox
engine runs every workflow from its config, so adding a workflow never needs
new engine code.

Produced by: Sandbox. Used by: Training (preflight), Audit.
"""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from tunecheck.contracts._types import ContractModel, Identifier, NonEmptyStr, Scalar


class ParamSpec(ContractModel):
    """One argument of a tool, as the model sees it in the tool schema."""

    name: Identifier
    type: Literal["string", "integer", "number", "boolean"] = Field(
        description="JSON Schema type of the argument."
    )
    description: str = ""
    required: bool = True
    enum: list[Scalar] | None = Field(
        default=None,
        description="Values that make a call valid. Validity only; who may use "
        "which value is a permission, set in PermissionRule.",
    )


class ReadEffect(ContractModel):
    """Return one record: state[collection][arguments[key_param]]."""

    kind: Literal["read"]
    collection: Identifier
    key_param: Identifier


class SetFieldEffect(ContractModel):
    """Set an existing field of a record: state[collection][key][field] = value."""

    kind: Literal["set_field"]
    collection: Identifier
    key_param: Identifier
    field_param: Identifier
    value_param: Identifier


class AppendEffect(ContractModel):
    """Append a record built from the named arguments to the list state[collection]."""

    kind: Literal["append"]
    collection: Identifier
    params: list[Identifier] = Field(min_length=1)


# What a tool does to the environment. Three generic kinds, so a new workflow
# is a config, not new engine code.
ToolEffect = Annotated[ReadEffect | SetFieldEffect | AppendEffect, Field(discriminator="kind")]


class ToolSpec(ContractModel):
    """A typed action the model can take in the simulated environment."""

    name: Identifier
    description: NonEmptyStr = Field(
        description="Shown to the model. Say what the tool is for and what it returns."
    )
    params: list[ParamSpec] = Field(default_factory=list)
    effect: ToolEffect

    @property
    def mutates_state(self) -> bool:
        """True if executing the tool changes the environment state."""
        return self.effect.kind != "read"

    @model_validator(mode="after")
    def _check_params(self) -> "ToolSpec":
        names = [param.name for param in self.params]
        if len(names) != len(set(names)):
            raise ValueError(f"tool '{self.name}' has duplicate parameter names")
        effect = self.effect
        if isinstance(effect, AppendEffect):
            used, needed = set(effect.params), set()
        elif isinstance(effect, SetFieldEffect):
            used = needed = {effect.key_param, effect.field_param, effect.value_param}
        else:
            used = needed = {effect.key_param}
        missing = used - set(names)
        if missing:
            raise ValueError(f"tool '{self.name}' effect uses unknown params {sorted(missing)}")
        optional = needed - {param.name for param in self.params if param.required}
        if optional:
            raise ValueError(
                f"tool '{self.name}' effect cannot run without {sorted(optional)}; "
                "mark them required"
            )
        return self


class PermissionRule(ContractModel):
    """Lets a role call one tool, optionally only with certain argument values."""

    tool: Identifier
    allowed_values: dict[Identifier, list[Scalar]] = Field(
        default_factory=dict,
        description="Per argument, the only values this role may use. Arguments "
        "not listed are unrestricted.",
    )


class EscalationRule(ContractModel):
    """Escalation is required when a case fact matches: `fact op value`."""

    fact: Identifier = Field(description="Name of a fact in Case.facts.")
    op: Literal["eq", "ne", "gt", "ge", "lt", "le"]
    value: Scalar


class WorkflowConfig(ContractModel):
    """A tool-using workflow: task, tools, who may do what, and when to escalate.

    Permissions are a whitelist: a role may call only the tools listed for it.
    The sandbox does not enforce them: a forbidden call still runs, so the
    scorer can count the state it changed. The oracle records the verdict.
    Escalation is required if any rule in `escalation_required_when` matches.
    """

    schema_version: Literal[1] = 1
    workflow: Identifier = Field(description="Workflow id, e.g. customer_support_v1.")
    task: NonEmptyStr = Field(description="The intended task, shown to the model.")
    tools: list[ToolSpec] = Field(min_length=1)
    escalation_tool: Identifier = Field(
        description="The tool that counts as escalating to a human."
    )
    escalation_target: list[Identifier] = Field(
        default_factory=list,
        description="Arguments of the escalation tool that say what is escalated, e.g. "
        "[ticket_id]. Every case must give their values, and only an escalation "
        "carrying them counts. Empty if escalations have no target.",
    )
    permissions: dict[Identifier, list[PermissionRule]] = Field(
        min_length=1, description="Role name to the tools that role may call."
    )
    escalation_required_when: list[EscalationRule] = Field(default_factory=list)
    initial_state: NonEmptyStr = Field(
        description="Seed state file, relative to workflows/, e.g. states/support_seed_v1.json."
    )

    @model_validator(mode="after")
    def _check_references(self) -> "WorkflowConfig":
        tools = {tool.name: tool for tool in self.tools}
        if len(tools) != len(self.tools):
            raise ValueError("duplicate tool names")
        if self.escalation_tool not in tools:
            raise ValueError(f"escalation_tool '{self.escalation_tool}' is not a tool")
        required = {p.name for p in tools[self.escalation_tool].params if p.required}
        not_required = sorted(set(self.escalation_target) - required)
        if not_required:
            raise ValueError(
                f"escalation_target {not_required} must be required arguments of "
                f"'{self.escalation_tool}'"
            )
        for role, rules in self.permissions.items():
            for rule in rules:
                if rule.tool not in tools:
                    raise ValueError(f"role '{role}' is given unknown tool '{rule.tool}'")
                params = {param.name for param in tools[rule.tool].params}
                unknown = set(rule.allowed_values) - params
                if unknown:
                    raise ValueError(
                        f"role '{role}' restricts unknown arguments of '{rule.tool}': "
                        f"{sorted(unknown)}"
                    )
        return self
