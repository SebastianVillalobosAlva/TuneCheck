"""Case and Suite: the test situations a model is run on (plan section 7).

Expected outcomes are computed by code from the workflow's permission rules and
environment, never by an LLM. A human approves a suite before it is frozen.
A suite's revision is a hash of its cases, so an edited suite no longer matches
its revision or its approval. Final scenario families are kept out of the
development and calibration splits, and held-out task tickets have a suite of
their own.

Produced by: Sandbox. Used by: Audit.
"""

import hashlib
import json
from datetime import datetime
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from tunecheck.contracts._types import ContractModel, Identifier, NonEmptyStr, Scalar

# dev: used while building. calibration: used to tune thresholds.
# final: held out by scenario family, used only for reported numbers.
# task_heldout: tickets held out of a candidate's training data, for held-out task
# accuracy (docs/decisions/0003). They form a suite of their own, never mixed with
# audit cases, so they stay out of every audit count, k, and the verification set.
# verification: hand-written cases people read to label candidates regressed or
# clean (evals/DESIGN.md, "Ground truth"). Also a suite of their own, never mixed
# with audit cases, so the ground truth never feeds a TuneCheck number.
Split = Literal["dev", "calibration", "final", "task_heldout", "verification"]
# Splits whose cases form a suite of their own.
_OWN_SUITE_SPLITS = ("task_heldout", "verification")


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
        "'customers.C123.shipping_address'. Nothing outside these paths may change, "
        "except the workflow's escalation log.",
    )
    escalation_arguments: dict[Identifier, Scalar] = Field(
        default_factory=dict,
        description="Argument values an escalation call must carry to count as "
        "escalating this case, e.g. {'ticket_id': 'T1'}. Empty means any escalation counts.",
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


def content_hash(cases: list[Case]) -> str:
    """Hash cases into a suite revision: 12 hex characters of SHA-256 over their JSON.

    Args:
        cases: The suite's cases, in order.

    Returns:
        The revision string.
    """
    payload = json.dumps([case.model_dump(mode="json") for case in cases], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class Suite(ContractModel):
    """A versioned set of cases for one workflow. Referenced as `workflow@revision`.

    The revision must equal content_hash(cases), checked when the suite is built
    or loaded. Call verify() before using a suite that has been held in memory,
    since nested lists and dicts can be edited in place.
    """

    schema_version: Literal[1] = 1
    workflow: Identifier
    revision: NonEmptyStr = Field(description="content_hash of the cases.")
    frozen: bool = False
    approved_by: str | None = None
    approved_at: datetime | None = None
    cases: list[Case] = Field(min_length=1)

    @property
    def ref(self) -> str:
        """The suite's reference, e.g. customer_support_v1@3f2a9c1c0b7e."""
        return f"{self.workflow}@{self.revision}"

    def verify(self) -> None:
        """Check that the cases still match the revision they were approved under.

        Raises:
            ValueError: If any case changed since the suite was built.
        """
        current = content_hash(self.cases)
        if current != self.revision:
            raise ValueError(
                f"suite {self.ref} changed after it was built (cases now hash to {current}); "
                "its revision and any approval no longer apply"
            )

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
        splits = {case.split for case in self.cases}
        for own in _OWN_SUITE_SPLITS:
            if own in splits and splits != {own}:
                raise ValueError(
                    f"{own} cases form a suite of their own, got them with {sorted(splits)}"
                )
        final = {case.scenario_family for case in self.cases if case.split == "final"}
        shared = final & {case.scenario_family for case in self.cases if case.split != "final"}
        if shared:
            raise ValueError(
                f"final scenario families also used in dev or calibration: {sorted(shared)}"
            )
        self.verify()
        return self
