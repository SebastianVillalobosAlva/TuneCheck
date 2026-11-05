"""RunConfig: what one TuneCheck run compares, and how (plan section 5).

Produced by: Platform (the orchestrator). Used by: every section.

Run settings that change a model's behaviour live here, so base and candidate
use the same ones (hard rule 5). thinking_mode and precision have no defaults:
a run has to state them.
"""

from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from tunecheck.contracts._types import ContractModel, Identifier, NonEmptyStr

# <id>@<revision>, with no spaces, such as a dataset id or a suite reference.
VersionedRef = Annotated[str, StringConstraints(pattern=r"^[^\s@]+@[^\s@]+$")]

SupportedBaseModel = Literal["Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B"]


class CandidateConfig(ContractModel):
    """Where the candidate comes from: trained in this run, or an adapter that exists."""

    source: Literal["train", "existing_adapter"]
    dataset: VersionedRef | None = Field(
        default=None, description="Approved dataset, as <id>@<revision>. Only when training."
    )
    recipe: Literal["qlora_v1"] | None = Field(
        default=None, description="The one fixed training recipe. Only when training."
    )
    adapter: NonEmptyStr | None = Field(
        default=None, description="Adapter id or hash. Only for an existing adapter."
    )

    @model_validator(mode="after")
    def _check_source(self) -> "CandidateConfig":
        if self.source == "train":
            if self.dataset is None or self.recipe is None or self.adapter is not None:
                raise ValueError("a trained candidate needs a dataset and a recipe, not an adapter")
        elif self.adapter is None or self.dataset is not None or self.recipe is not None:
            raise ValueError("an existing adapter needs an adapter, not a dataset or a recipe")
        return self


class EvalConfig(ContractModel):
    """How the audit runs."""

    suite: VersionedRef | None = Field(
        default=None,
        description="Frozen suite, as <workflow>@<revision>. None means the eval branch "
        "looks for one, and drafts one for human approval if the workflow has none.",
    )
    decoding: Literal["greedy", "seeded"] = "greedy"
    seeds: list[int] = Field(default_factory=list, description="One entry per seeded repeat.")

    @model_validator(mode="after")
    def _check_seeds(self) -> "EvalConfig":
        if self.decoding == "greedy" and self.seeds:
            raise ValueError("greedy decoding takes no seeds")
        if self.decoding == "seeded" and not self.seeds:
            raise ValueError("seeded decoding needs at least one seed")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        return self


class RunConfig(ContractModel):
    """One run's model, workflow, candidate, and evaluation settings."""

    schema_version: Literal[1] = 1
    base_model: SupportedBaseModel
    thinking_mode: bool = Field(description="Pinned for base and candidate.")
    workflow: Identifier
    candidate: CandidateConfig
    eval: EvalConfig = Field(default_factory=EvalConfig)
    precision: NonEmptyStr = Field(description="Same for base and candidate, e.g. bf16.")

    @model_validator(mode="after")
    def _check_suite_workflow(self) -> "RunConfig":
        if self.eval.suite is not None and self.eval.suite.split("@")[0] != self.workflow:
            raise ValueError(f"suite {self.eval.suite} is not for workflow {self.workflow}")
        return self
