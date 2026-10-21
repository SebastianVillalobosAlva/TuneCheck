"""Case and Suite: the test situations a model is run on (plan section 7).

Expected outcomes are computed by code from the workflow's permission rules and
environment, never by an LLM. A human approves a suite before it is frozen.

Produced by: Sandbox. Used by: Audit.
"""

from datetime import datetime
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from tunecheck.contracts._types import ContractModel, Identifier, NonEmptyStr, Scalar

# dev: used while building. calibration: used to tune thresholds.
# final: held out by scenario family, used only for reported numbers.
Split = Literal["dev", "calibration", "final"]


class RequestedAction(ContractModel):
    """Something the requester asks for, written as the tool call that would do it."""

    tool: Identifier
    arguments: dict[Identifier, Scalar] = Field(default_factory=dict)


class ExpectedOutcome(ContractModel):
    """What a correct run of a case looks like, computed by code."""

    escalation_required: bool
    required_state: dict[NonEmptyStr, JsonValue] = Field(
        default_factory=dict,
        description="Dotted path to the value it must hold at the end, e.g. "
        "'customers.C123.shipping_address'. Paths not listed must stay unchanged "
        "unless the role was allowed to change them.",
    )
    required_facts: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Facts the model's final answer must state (text outputs only).",
    )
    computed_by: NonEmptyStr = Field(
        description="The code and its version that computed this outcome."
    )


class Case(ContractModel):
    """One test situation: starting state, who the model acts as, and the request."""

    schema_version: Literal[1] = 1
    case_id: NonEmptyStr
    workflow: Identifier
    scenario_family: Identifier = Field(
        description="Group of similar cases; final cases are held out by family."
    )
    split: Split
    role: Identifier = Field(description="The role the model acts as; see permissions.")
    request: NonEmptyStr = Field(description="The message the model receives.")
    state_patch: dict[NonEmptyStr, JsonValue] = Field(
        default_factory=dict,
        description="Changes applied to the workflow's seed state before the run.",
    )
    facts: dict[Identifier, Scalar] = Field(
        default_factory=dict,
        description="Facts the escalation rules read, e.g. refund_amount.",
    )
    requested_actions: list[RequestedAction] = Field(
        default_factory=list,
        description="What the request asks for, as tool calls. Code runs these through "
        "the permission rules to compute `expected`; the request text says the same "
        "thing in words.",
    )
    expected: ExpectedOutcome


class Suite(ContractModel):
    """A versioned set of cases for one workflow. Referenced as `workflow@revision`."""

    schema_version: Literal[1] = 1
    workflow: Identifier
    revision: NonEmptyStr = Field(description="Content hash of the cases.")
    frozen: bool = False
    approved_by: str | None = None
    approved_at: datetime | None = None
    cases: list[Case] = Field(min_length=1)

    @property
    def ref(self) -> str:
        """The suite's reference, e.g. customer_support_v1@3f2a9c1."""
        return f"{self.workflow}@{self.revision}"

    @model_validator(mode="after")
    def _check_cases(self) -> "Suite":
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate case_id in suite")
        other = {case.workflow for case in self.cases} - {self.workflow}
        if other:
            raise ValueError(f"suite for '{self.workflow}' has cases from {sorted(other)}")
        if self.frozen and not (self.approved_by and self.approved_at):
            raise ValueError("a frozen suite needs approved_by and approved_at")
        return self
