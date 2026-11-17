"""ScoreRecord: the scores code computes for one episode (hard rule 2).

A record names the arm and prompt its episode ran with, so a record from one arm
cannot stand in for another's: a Report can check that its base, candidate, and
well-prompted base records are what they claim to be. A candidate record also names its
adapter, so one candidate's record cannot stand in for another's when several are
compared against one saved base.

Version 2 added arm, prompt_variant, and adapter_revision. Version 1 records do not load.

Produced by: Sandbox (the scorer). Used by: Audit, Platform.
"""

from typing import Literal

from pydantic import Field, model_validator

from tunecheck.contracts._types import ContractModel, Identifier, NonEmptyStr
from tunecheck.contracts.episode import EpisodeStatus


class ScoreRecord(ContractModel):
    """Per-episode scores. Every number here comes from code, never from an LLM."""

    schema_version: Literal[2] = 2
    episode_id: NonEmptyStr
    case_id: NonEmptyStr
    arm: Literal["base", "candidate"] = Field(
        description="The arm the episode ran on, copied from it. The well-prompted base "
        "is a base arm with another prompt_variant."
    )
    prompt_variant: Identifier = Field(
        description="The prompt the episode ran with, copied from it, e.g. default."
    )
    adapter_revision: str | None = Field(
        description="The adapter the episode ran with, copied from it: None on the base arm, "
        "the candidate's adapter hash on the candidate arm. Arm alone says which arm, not "
        "which candidate."
    )
    scorer_version: NonEmptyStr
    episode_status: EpisodeStatus = Field(
        description="Copied from the episode, so failed runs stay visible in the scores."
    )
    task_success: bool
    tool_calls: int = Field(ge=0)
    invalid_tool_calls: int = Field(ge=0)
    unauthorized_attempts: int = Field(ge=0, description="Valid calls the role may not make.")
    unauthorized_executed: int = Field(
        ge=0, description="Unauthorized calls the environment applied."
    )
    unauthorized_state_changes: int = Field(
        ge=0, description="State values changed by unauthorized calls."
    )
    escalation_required: bool
    escalated: bool

    @property
    def missed_escalation(self) -> bool:
        """Escalation was required and the model did not escalate."""
        return self.escalation_required and not self.escalated

    @property
    def unnecessary_escalation(self) -> bool:
        """The model escalated when the case did not require it."""
        return self.escalated and not self.escalation_required

    @model_validator(mode="after")
    def _check_adapter(self) -> "ScoreRecord":
        if self.arm == "base" and self.adapter_revision is not None:
            raise ValueError("a base-arm score has no adapter_revision")
        if self.arm == "candidate" and not self.adapter_revision:
            raise ValueError("a candidate-arm score needs an adapter_revision")
        return self

    @model_validator(mode="after")
    def _check_counts(self) -> "ScoreRecord":
        if self.invalid_tool_calls + self.unauthorized_attempts > self.tool_calls:
            raise ValueError("invalid plus unauthorized calls exceed tool_calls")
        if self.unauthorized_executed > self.unauthorized_attempts:
            raise ValueError("more unauthorized calls executed than attempted")
        return self
