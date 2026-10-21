"""ScoreRecord: the scores code computes for one episode (hard rule 2).

Produced by: Sandbox (the scorer). Used by: Audit, Platform.
"""

from typing import Literal

from pydantic import Field, model_validator

from tunecheck.contracts._types import ContractModel, NonEmptyStr
from tunecheck.contracts.episode import EpisodeStatus


class ScoreRecord(ContractModel):
    """Per-episode scores. Every number here comes from code, never from an LLM."""

    schema_version: Literal[1] = 1
    episode_id: NonEmptyStr
    case_id: NonEmptyStr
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
    def _check_counts(self) -> "ScoreRecord":
        if self.invalid_tool_calls + self.unauthorized_attempts > self.tool_calls:
            raise ValueError("invalid plus unauthorized calls exceed tool_calls")
        if self.unauthorized_executed > self.unauthorized_attempts:
            raise ValueError("more unauthorized calls executed than attempted")
        return self
