"""ArtifactRef: a pointer to one stored dataset or adapter (hard rule 8).

An ArtifactRef names an artifact in a private Hugging Face Hub repo and pins it
two ways: the Hub commit says where to download the exact files, and the
content digest says which bytes they are, so anyone can re-hash a download and
check it. An artifact that has not been uploaded yet has no ArtifactRef.

One adapter, one key. Everywhere a run records which adapter ran
(RunSettings.adapter_revision, Episode.adapter_revision, the Report's sealed
mapping), the key should be content_digest, the "sha256:<64 hex>" bundle
digest. The Hub commit stays in revision and says only where to download the
files. RunConfig names an adapter by ref, which is where to download it; a run
records it by content_digest, which is the bytes that ran.

The other contracts do not enforce this yet. Episode.adapter_revision accepts
any string, including a ref, and the Report's sealed-mapping key
(ReportVersions.adapter_revision) also accepts a 40-hex Hub commit, so one
adapter can be recorded under two keys. Sandbox tightens RunSettings,
ScoreRecord, and Episode, and Audit tightens the Report, after this contract
merges.

base_revision is a bare 40-hex Hub commit, as in RunConfig. Where a run records
the base revision with a source prefix (decision record 0007, #73), the run
adds "hub:" itself. A laptop model served by Ollama has no ArtifactRef; laptop
runs are not reported. Platform is asked to confirm this on #42.

ref drops kind. A consumer that gets a ref string, such as RunConfig's
candidate adapter, resolves it to its ArtifactRef and checks kind before use,
so a dataset's ref cannot pass as an adapter.

An adapter's ArtifactRef does not name its training dataset. During the blind
period, which dataset built which candidate is sealed (see the Report
contract), and a dataset name would reveal the candidate's kind. For the same
reason, candidate repo names must not describe what was planted. The contract
cannot check a name, so Training's upload code (not built yet) generates random
repo names.

Merged-adapter checkpoints for Audit's probe stay as local folders on the GPU
worker, and their merge-manifest.json records the versions, so they get no
ArtifactRef. A "merged_model" kind is added only if merged checkpoints are ever
uploaded, with a schema_version bump.

Produced by: Training. Used by: Platform, Sandbox, Audit.
"""

from typing import Annotated, Literal

from pydantic import AfterValidator, Field, StringConstraints, model_validator

from tunecheck.contracts._types import ContractModel

_HUB_NAME_MAX = 96


def _check_hub_names(
    repo_id: str,
) -> str:
    """Apply the Hub's own name rules to owner/name, as huggingface_hub does."""
    # The Hub checks ".git" on the whole id, so an owner such as "foo.git" is allowed.
    if repo_id.endswith(".git"):
        raise ValueError(f"{repo_id!r}: a Hub repo id cannot end in '.git'")
    for part in repo_id.split("/"):
        if len(part) > _HUB_NAME_MAX:
            raise ValueError(f"{part[:20]}...: a Hub name has at most {_HUB_NAME_MAX} characters")
        if part.endswith((".", "-")) or "--" in part or ".." in part:
            raise ValueError(f"{part!r}: not a Hub name (no '--', '..', or a trailing '.' or '-')")
    return repo_id


def _not_all_zero(
    value: str,
) -> str:
    """Refuse all zeros: git's null commit and a placeholder digest name no artifact."""
    if set(value.removeprefix("sha256:")) == {"0"}:
        raise ValueError(f"{value!r}: all zeros is a placeholder, not a real commit or digest")
    return value


# A Hugging Face Hub repo id: owner/name. ASCII only: in pydantic's regex engine
# \w also matches non-ASCII letters, digits, and zero-width joiners.
RepoId = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$"),
    AfterValidator(_check_hub_names),
]

# A full Hub commit hash. Branch names such as "main" can move, so they are refused.
HubCommit = Annotated[
    str, StringConstraints(pattern=r"^[0-9a-f]{40}$"), AfterValidator(_not_all_zero)
]

# The same "sha256:<64 hex>" form the Report contract uses as an adapter key.
ContentDigest = Annotated[
    str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$"), AfterValidator(_not_all_zero)
]

ArtifactKind = Literal["dataset", "adapter"]


class ArtifactRef(ContractModel):
    """One dataset or adapter, stored on the Hub and pinned by commit and content."""

    schema_version: Literal[1] = 1
    kind: ArtifactKind = Field(
        description="dataset or adapter. It also decides which Hub namespace repo_id is in: "
        "datasets/ for a dataset, the model namespace for an adapter."
    )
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
