"""RunConfig: what one TuneCheck run compares, and how (plan section 5).

Produced by: Platform (the orchestrator). Used by: every section.

Run settings that change a model's behaviour live here, so base and candidate
use the same ones (hard rule 5). thinking_mode and precision have no defaults:
a run has to state them.
"""

import hashlib
import json
from typing import Annotated, Literal

from pydantic import Field, StrictInt, StringConstraints, model_validator

from tunecheck.contracts._types import ContractModel, Identifier, NonEmptyStr

# <id>@<revision>, with no spaces, such as a suite reference (workflow@revision).
VersionedRef = Annotated[str, StringConstraints(pattern=r"^[^\s@]+@[^\s@]+$")]

# <repo_id>@<40-hex Hub commit>: the form of ArtifactRef.ref in #42. The repo id
# is owner/name, and the revision is a full commit hash. Branch names such as
# "main" can move, so the same config could pick up different bytes on two days
# (hard rule 8); short hashes, uppercase hex and tags like "latest" are refused.
HubArtifactRef = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*@[0-9a-f]{40}$"),
]

# A full Hub commit hash, the same rule as HubCommit in #42.
HubCommit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]

# 64 lowercase hex characters, the same rule as Sha256 in the Report contract.
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]

# Sandbox's compare default, and what every schema_version 1 config ran with.
DEFAULT_MAX_SERVER_ERRORS_PER_CASE = 2

SupportedBaseModel = Literal["Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B"]


class CandidateConfig(ContractModel):
    """Where the candidate comes from: trained in this run, or an adapter that exists."""

    source: Literal["train", "existing_adapter"]
    dataset: HubArtifactRef | None = Field(
        default=None,
        description="Approved dataset, as <repo_id>@<40-hex Hub commit>. A branch name or "
        "short hash is refused. Only when training.",
    )
    recipe: Literal["qlora_v1"] | None = Field(
        default=None, description="The one fixed training recipe. Only when training."
    )
    adapter: HubArtifactRef | None = Field(
        default=None,
        description="Existing adapter, as <repo_id>@<40-hex Hub commit>, the form of "
        "ArtifactRef.ref. Training resolves it and checks its base_model and base_revision "
        "against this config. Only for an existing adapter.",
    )
    sealed_mapping_sha256: Sha256 | None = Field(
        default=None,
        description="Set when the adapter is a sealed evaluation candidate: the digest of "
        "the sealed mapping. The handler then reports the candidate as sealed. Only for "
        "an existing adapter.",
    )

    @model_validator(mode="after")
    def _check_source(self) -> "CandidateConfig":
        if self.source == "train":
            if self.dataset is None or self.recipe is None or self.adapter is not None:
                raise ValueError("a trained candidate needs a dataset and a recipe, not an adapter")
            if self.sealed_mapping_sha256 is not None:
                raise ValueError("only an existing adapter can be sealed")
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
    max_server_errors_per_case: StrictInt = Field(
        default=DEFAULT_MAX_SERVER_ERRORS_PER_CASE,
        ge=0,
        description="Most model server errors one case may have in one arm before AUDIT_RUN "
        "stops, passed to Sandbox's compare. The default is compare's own. A server error "
        "records no episode, so this changes when a run stops, never a score.",
    )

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

    # 2 added eval.max_server_errors_per_case. A saved version 1 config still
    # loads, with the default of 2, which is what compare used for it.
    schema_version: Literal[1, 2] = 2
    base_model: SupportedBaseModel
    base_revision: HubCommit = Field(
        description="Full Hub commit hash of the base model. An existing adapter trained "
        "on another base revision is refused at CONFIGURED."
    )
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

    @model_validator(mode="after")
    def _check_version_1_ceiling(self) -> "RunConfig":
        if (
            self.schema_version == 1
            and self.eval.max_server_errors_per_case != DEFAULT_MAX_SERVER_ERRORS_PER_CASE
        ):
            raise ValueError(
                "schema_version 1 has no max_server_errors_per_case; use schema_version 2"
            )
        return self

    def revision(self) -> str:
        """Hash of this config as `sha256:<hex>`, the Report's `config_revision`.

        The hash is of the config as JSON with sorted keys and no spaces, so two
        equal configs give the same revision whatever order their fields came in.
        A schema_version 1 config leaves out max_server_errors_per_case, which
        version 1 did not have, so it keeps the revision it was saved with.
        """
        data = self.model_dump(mode="json")
        if self.schema_version == 1:
            del data["eval"]["max_server_errors_per_case"]
        text = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
