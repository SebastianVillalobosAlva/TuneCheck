"""ArtifactRef: a pointer to one stored dataset or adapter (hard rule 8).

An ArtifactRef names an artifact in a private Hugging Face Hub repo and pins it
two ways: the Hub commit says where to download the exact files, and the
content digest says which bytes they are, so anyone can re-hash a download and
check it. An artifact that has not been uploaded yet has no ArtifactRef.

An adapter's ArtifactRef does not name its training dataset. During the blind
period, which dataset built which candidate is sealed (see the Report
contract), and a dataset name would reveal the candidate's kind. For the same
reason, candidate repo names should not describe what was planted.

Produced by: Training. Used by: Platform, Sandbox, Audit.
"""

from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from tunecheck.contracts._types import ContractModel

# A Hugging Face Hub repo id: owner/name.
RepoId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")]

# A full Hub commit hash. Branch names such as "main" can move, so they are refused.
HubCommit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]

# The same "sha256:<64 hex>" form the Report contract uses as an adapter key.
ContentDigest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]

ArtifactKind = Literal["dataset", "adapter"]


class ArtifactRef(ContractModel):
    """One dataset or adapter, stored on the Hub and pinned by commit and content."""

    schema_version: Literal[1] = 1
    kind: ArtifactKind
    repo_id: RepoId = Field(description="Private Hub repo that stores it, e.g. owner/name.")
    revision: HubCommit = Field(description="Full Hub commit hash of the upload.")
    content_digest: ContentDigest = Field(
        description="sha256 of the artifact's files. For an adapter, the bundle digest "
        "of its weights and adapter config, as Training's provenance code computes it."
    )
    base_model: RepoId | None = Field(
        default=None,
        description="Adapters only: the Hub id of the base model it was trained on.",
    )
    base_revision: HubCommit | None = Field(
        default=None,
        description="Adapters only: the base model's full Hub commit hash.",
    )

    @property
    def ref(self) -> str:
        """The artifact as `<repo_id>@<revision>`, the form RunConfig uses."""
        return f"{self.repo_id}@{self.revision}"

    @model_validator(mode="after")
    def _check_base(self) -> "ArtifactRef":
        has_base = (self.base_model is not None, self.base_revision is not None)
        if self.kind == "adapter" and has_base != (True, True):
            raise ValueError("an adapter needs both base_model and base_revision")
        if self.kind == "dataset" and any(has_base):
            raise ValueError("a dataset has no base_model or base_revision")
        return self
