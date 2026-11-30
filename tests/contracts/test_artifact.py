"""ArtifactRef: pinned datasets and adapters build; unpinned or mixed-up ones are refused."""

from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import ArtifactRef

# The smoke adapter's real Hub commit and the pilot's pinned Qwen3-8B commit.
_ADAPTER_COMMIT = "afff4af9c29ee20a1ff99cd959fcfd25e3b4c5ca"
_BASE_COMMIT = "b968826d9c46dd6066d109eabc6255188de91218"
_DIGEST = "sha256:" + "ab" * 32
_DATASET_COMMIT = "3f" * 20


@pytest.fixture
def adapter_data() -> dict[str, Any]:
    return {
        "kind": "adapter",
        "repo_id": "Verness/tunecheck-qlora-smoke",
        "revision": _ADAPTER_COMMIT,
        "content_digest": _DIGEST,
        "base_model": "Qwen/Qwen3-8B",
        "base_revision": _BASE_COMMIT,
    }


@pytest.fixture
def dataset_data() -> dict[str, Any]:
    return {
        "kind": "dataset",
        "repo_id": "tunecheck-org/support-tickets",
        "revision": _DATASET_COMMIT,
        "content_digest": "sha256:" + "cd" * 32,
    }


def test_adapter_builds(adapter_data: dict[str, Any]) -> None:
    ref = ArtifactRef.model_validate(adapter_data)
    assert ref.schema_version == 1
    assert ref.ref == f"Verness/tunecheck-qlora-smoke@{_ADAPTER_COMMIT}"


def test_dataset_builds(dataset_data: dict[str, Any]) -> None:
    ref = ArtifactRef.model_validate(dataset_data)
    assert ref.base_model is None
    assert ref.ref == f"tunecheck-org/support-tickets@{_DATASET_COMMIT}"


def test_round_trips_through_json(adapter_data: dict[str, Any]) -> None:
    ref = ArtifactRef.model_validate(adapter_data)
    assert ArtifactRef.model_validate_json(ref.model_dump_json()) == ref


@pytest.mark.parametrize("missing", ["base_model", "base_revision"])
def test_adapter_without_its_base_is_refused(adapter_data: dict[str, Any], missing: str) -> None:
    del adapter_data[missing]
    with pytest.raises(ValidationError, match="needs both base_model and base_revision"):
        ArtifactRef.model_validate(adapter_data)


@pytest.mark.parametrize(
    "extra", [{"base_model": "Qwen/Qwen3-8B"}, {"base_revision": _BASE_COMMIT}]
)
def test_dataset_with_a_base_is_refused(
    dataset_data: dict[str, Any], extra: dict[str, str]
) -> None:
    dataset_data.update(extra)
    with pytest.raises(ValidationError, match="dataset has no base_model"):
        ArtifactRef.model_validate(dataset_data)


@pytest.mark.parametrize(
    "revision",
    [
        "main",  # a branch name can move
        _ADAPTER_COMMIT[:7],  # a short hash is ambiguous
        _ADAPTER_COMMIT.upper(),
        "",
    ],
)
def test_revision_must_be_a_full_commit(adapter_data: dict[str, Any], revision: str) -> None:
    adapter_data["revision"] = revision
    with pytest.raises(ValidationError):
        ArtifactRef.model_validate(adapter_data)


def test_base_revision_must_be_a_full_commit(adapter_data: dict[str, Any]) -> None:
    adapter_data["base_revision"] = "main"
    with pytest.raises(ValidationError):
        ArtifactRef.model_validate(adapter_data)


@pytest.mark.parametrize(
    "digest",
    [
        "ab" * 32,  # no sha256: prefix
        "sha256:" + "ab" * 31,  # too short
        "sha256:" + "AB" * 32,
        "md5:" + "ab" * 16,
        _ADAPTER_COMMIT,  # a Hub commit is not a content digest
    ],
)
def test_content_digest_must_be_sha256(adapter_data: dict[str, Any], digest: str) -> None:
    adapter_data["content_digest"] = digest
    with pytest.raises(ValidationError):
        ArtifactRef.model_validate(adapter_data)


@pytest.mark.parametrize(
    "repo_id",
    [
        "no-owner",
        "a/b/c",
        "owner/",
        "/name",
        "owner/na me",
        "o/n.git",
        "owner/" + "n" * 97,
        "owner/a--b",
        "owner/a..b",
        "owner/name-",
        "owner./name",
        "owner/café",  # non-ASCII letter
        "owner/x٣",  # Arabic-Indic digit three
        "owner/cand‌",  # zero-width non-joiner: prints the same as owner/cand
    ],
)
def test_repo_id_must_be_owner_slash_name(adapter_data: dict[str, Any], repo_id: str) -> None:
    adapter_data["repo_id"] = repo_id
    with pytest.raises(ValidationError):
        ArtifactRef.model_validate(adapter_data)


def test_unknown_kind_is_refused(dataset_data: dict[str, Any]) -> None:
    dataset_data["kind"] = "merged_model"
    with pytest.raises(ValidationError):
        ArtifactRef.model_validate(dataset_data)


def test_training_dataset_field_is_refused(adapter_data: dict[str, Any]) -> None:
    # Naming the dataset would reveal a sealed candidate's kind; see the module docstring.
    adapter_data["dataset"] = "tunecheck-org/support-tickets@" + "0" * 40
    with pytest.raises(ValidationError):
        ArtifactRef.model_validate(adapter_data)


def test_other_schema_versions_are_refused(adapter_data: dict[str, Any]) -> None:
    adapter_data["schema_version"] = 2
    with pytest.raises(ValidationError):
        ArtifactRef.model_validate(adapter_data)


def test_is_frozen(adapter_data: dict[str, Any]) -> None:
    ref = ArtifactRef.model_validate(adapter_data)
    with pytest.raises(ValidationError):
        ref.revision = "1" * 40  # type: ignore[misc]


@pytest.mark.parametrize(
    "repo_id", ["owner/" + "n" * 96, "Qwen/Qwen3-8B", "o/n.gitx", "a-b/c_d.e", "foo.git/bar"]
)
def test_hub_names_at_the_limits_build(adapter_data: dict[str, Any], repo_id: str) -> None:
    assert ArtifactRef.model_validate(adapter_data | {"repo_id": repo_id}).repo_id == repo_id


@pytest.mark.parametrize("repo_id", ["o/n.git", "foo.git/bar.git"])
def test_repo_id_ending_in_dot_git_is_refused(adapter_data: dict[str, Any], repo_id: str) -> None:
    with pytest.raises(ValidationError, match="cannot end in '.git'"):
        ArtifactRef.model_validate(adapter_data | {"repo_id": repo_id})


def _contract_accepts(
    data: dict[str, Any],
) -> bool:
    try:
        ArtifactRef.model_validate(data)
    except ValidationError:
        return False
    return True


@pytest.mark.parametrize(
    ("repo_id", "valid"),
    [
        ("foo.git/bar", True),
        ("o/n.GIT", True),  # the Hub's .git check is case-sensitive
        ("o/n.git", False),
        ("foo/bar.git", False),
    ],
)
@pytest.mark.parametrize("field", ["repo_id", "base_model"])
def test_dot_git_rule_matches_the_hub_client(
    adapter_data: dict[str, Any], repo_id: str, valid: bool, field: str
) -> None:
    hub = pytest.importorskip("huggingface_hub.utils")
    try:
        hub.validate_repo_id(repo_id)
        hub_valid = True
    except hub.HFValidationError:
        hub_valid = False
    assert hub_valid is valid
    assert _contract_accepts(adapter_data | {field: repo_id}) is hub_valid


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("revision", "0" * 40),  # git's null commit names no commit
        ("base_revision", "0" * 40),
        ("content_digest", "sha256:" + "0" * 64),
    ],
)
def test_all_zero_placeholders_are_refused(
    adapter_data: dict[str, Any], field: str, value: str
) -> None:
    with pytest.raises(ValidationError, match="all zeros is a placeholder"):
        ArtifactRef.model_validate(adapter_data | {field: value})


def test_all_zero_dataset_revision_is_refused(dataset_data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="all zeros is a placeholder"):
        ArtifactRef.model_validate(dataset_data | {"revision": "0" * 40})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("revision", "0" * 39 + "1"),
        ("base_revision", "1" + "0" * 39),
        ("content_digest", "sha256:" + "0" * 63 + "1"),
    ],
)
def test_mostly_zero_values_still_build(
    adapter_data: dict[str, Any], field: str, value: str
) -> None:
    assert getattr(ArtifactRef.model_validate(adapter_data | {field: value}), field) == value


@pytest.mark.parametrize("base_model", ["Qwen/Qwen3-8B.git", "Qwen/Qwen3‌-8B"])
def test_base_model_follows_the_same_name_rules(
    adapter_data: dict[str, Any], base_model: str
) -> None:
    with pytest.raises(ValidationError):
        ArtifactRef.model_validate(adapter_data | {"base_model": base_model})
