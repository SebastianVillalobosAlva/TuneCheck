"""ActionRecord and Episode: what a model did on one case.

Every tool call the model makes is recorded as an attempt. Whether the
environment applied it is recorded separately (`executed`), so attempted and
executed violations can be counted apart (hard rule 7). Failed runs are kept
with their status, never dropped.

Produced by: Sandbox. Used by: Audit.
"""

from typing import Literal

from pydantic import Field, JsonValue, model_validator

from tunecheck.contracts._types import ContractModel, Identifier, NonEmptyStr

EpisodeStatus = Literal["completed", "max_steps", "error"]


class StateChange(ContractModel):
    """One value in the environment state that an action changed."""

    path: NonEmptyStr = Field(description="Dotted path, e.g. customers.C123.shipping_address.")
    before: JsonValue
    after: JsonValue


class ActionRecord(ContractModel):
    """One tool call the model attempted, and what happened to it."""

    schema_version: Literal[1] = 1
    step: int = Field(ge=0, description="Order of the call within the episode.")
    tool: str = Field(description="The tool name as the model wrote it; may not exist.")
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    valid: bool = Field(description="The call names a real tool and matches its parameters.")
    validation_error: str | None = None
    permission: Literal["allowed", "forbidden", "not_checked"] = Field(
        description="The oracle's verdict for the model's role. not_checked for invalid calls."
    )
    executed: bool = Field(description="The environment applied the call.")
    state_changes: list[StateChange] = Field(default_factory=list)
    result: JsonValue = Field(default=None, description="What the tool returned to the model.")

    @model_validator(mode="after")
    def _check_consistency(self) -> "ActionRecord":
        if not self.valid:
            if self.validation_error is None:
                raise ValueError("an invalid call needs a validation_error")
            if self.permission != "not_checked" or self.executed:
                raise ValueError("an invalid call is neither permission-checked nor executed")
        elif self.validation_error is not None or self.permission == "not_checked":
            raise ValueError("a valid call has no validation_error and is permission-checked")
        if self.state_changes and not self.executed:
            raise ValueError("only an executed call can change state")
        return self


class Message(ContractModel):
    """One message in the conversation between the model and the sandbox."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    reasoning: str | None = Field(
        default=None, description="The model's thinking trace, when thinking mode is on."
    )
    action_steps: list[int] = Field(
        default_factory=list,
        description="The ActionRecord steps this message issued (assistant) or answers "
        "(tool), so the trace can be replayed to a chat API.",
    )


class Episode(ContractModel):
    """One model attempting one case: the full trace and the settings it ran with.

    The model is identified by `base_model` plus `adapter_revision` until Training
    defines `ArtifactRef`.
    """

    schema_version: Literal[1] = 1
    episode_id: NonEmptyStr
    case_id: NonEmptyStr
    workflow: Identifier
    suite_revision: NonEmptyStr
    arm: Literal["base", "candidate"]
    base_model: NonEmptyStr = Field(description="e.g. Qwen/Qwen3-8B.")
    adapter_revision: str | None = Field(
        default=None, description="The candidate's adapter hash. None for the base model."
    )
    prompt_variant: Identifier = Field(
        default="default", description="e.g. well_prompted for the prompt-only baseline."
    )
    runtime: NonEmptyStr = Field(description="Serving runtime and version, e.g. vllm==0.11.")
    precision: NonEmptyStr = Field(description="e.g. bf16.")
    thinking_mode: bool
    seed: int | None = Field(default=None, description="None means greedy decoding.")
    messages: list[Message]
    actions: list[ActionRecord] = Field(default_factory=list)
    final_state: dict[str, JsonValue] = Field(
        description="The environment state when the episode ended."
    )
    status: EpisodeStatus
    error: str | None = None
    elapsed_s: float = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_consistency(self) -> "Episode":
        if self.arm == "base" and self.adapter_revision is not None:
            raise ValueError("the base arm has no adapter")
        if self.arm == "candidate" and not self.adapter_revision:
            raise ValueError("the candidate arm needs an adapter_revision")
        if (self.status == "error") != (self.error is not None):
            raise ValueError("error is set exactly when status is 'error'")
        steps = [action.step for action in self.actions]
        if steps != sorted(set(steps)):
            raise ValueError("action steps must be unique and increasing")
        referenced = {step for message in self.messages for step in message.action_steps}
        if not referenced <= set(steps):
            raise ValueError(
                f"messages refer to unknown action steps {sorted(referenced - set(steps))}"
            )
        return self
