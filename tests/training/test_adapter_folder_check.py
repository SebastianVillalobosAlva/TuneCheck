"""check_adapter_folder: the adapter folder rule, run before any server exists."""

import json
from pathlib import Path

import httpx
import pytest

from tunecheck.training import check_adapter_folder
from tunecheck.training.provenance import adapter_digest, collect_provenance

REVISION = "a" * 40
HUB_REVISION = "b" * 40
MODEL = "Qwen/Qwen3-8B"
BUNDLE_MISMATCH = "adapter bundle digest does not match both local files"
NO_IDENTITY = "adapter requires a bundle SHA256 or a repo and immutable Hub revision"
UNEXPECTED = "adapter directory contains unexpected files or directories"


def _adapter(
    path: Path,
    config: dict | None = None,
) -> str:
    """Write a two-file adapter folder and return its sha256 bundle identity."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_model.safetensors").write_bytes(b"weights")
    (path / "adapter_config.json").write_text(
        json.dumps(config or {"base_model_name_or_path": MODEL, "revision": REVISION})
    )
    return f"sha256:{adapter_digest(path)}"


def _check(
    path: Path,
    **kwargs,
) -> dict:
    options = {"model_id": MODEL, "base_revision": REVISION}
    options.update(kwargs)
    return check_adapter_folder(path, **options)


def _served(
    path: Path,
    identity: str,
) -> dict:
    """collect_provenance on the same folder, with a server that matches in every other way."""
    responses = {
        "/version": {"version": "0.32.0"},
        "/v1/models": {
            "data": [
                {"id": MODEL, "root": MODEL, "parent": None},
                {"id": "candidate", "root": str(path.resolve()), "parent": MODEL},
            ]
        },
        "/server_info": {
            "vllm_config": {
                "model_config": {
                    "model": MODEL,
                    "revision": REVISION,
                    "dtype": "torch.bfloat16",
                    "quantization": None,
                }
            }
        },
    }
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=responses[req.url.path]))
    with httpx.Client(transport=transport) as client:
        return collect_provenance(
            base_url="http://localhost:8000/v1",
            model_id=MODEL,
            runtime="vllm==0.32.0",
            precision="bf16",
            base_revision=REVISION,
            candidate_model_id="candidate",
            adapter_path=path,
            adapter_revision=identity,
            client=client,
        )


def test_it_is_part_of_trainings_public_interface():
    import tunecheck.training

    assert "check_adapter_folder" in tunecheck.training.__all__


@pytest.mark.parametrize(
    "extras", [[], ["README.md"], ["smoke-result.json"], ["README.md", "smoke-result.json"]]
)
def test_a_folder_with_only_the_allowed_files_passes(tmp_path, extras):
    identity = _adapter(tmp_path)
    for name in extras:
        (tmp_path / name).write_text("{}")
    result = _check(tmp_path, adapter_revision=identity)
    assert result == {"verified": True, "errors": [], "evidence": result["evidence"]}
    assert result["evidence"]["adapter_bundle_sha256"] == identity.removeprefix("sha256:")
    assert set(result["evidence"]["adapter_files_sha256"]) == {
        "adapter_model.safetensors",
        "adapter_config.json",
    }


@pytest.mark.parametrize(
    "extra", ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "nested"]
)
def test_any_other_file_or_folder_blocks(tmp_path, extra):
    identity = _adapter(tmp_path)
    if extra == "nested":
        (tmp_path / extra).mkdir()
    else:
        (tmp_path / extra).write_text("x")
    result = _check(tmp_path, adapter_revision=identity)
    assert result["verified"] is False
    assert UNEXPECTED in result["errors"]


def test_a_missing_folder_is_an_error_not_an_exception(tmp_path):
    result = _check(tmp_path / "not-there", adapter_revision="sha256:" + "0" * 64)
    assert result["verified"] is False
    assert result["errors"] == [
        "adapter folder evidence unavailable or malformed (FileNotFoundError)"
    ]


def test_a_file_in_place_of_the_folder_is_refused(tmp_path):
    path = tmp_path / "adapter"
    path.write_text("not a folder")
    result = _check(path, adapter_revision="sha256:" + "0" * 64)
    assert result["errors"] == ["adapter path is not a directory"]


@pytest.mark.parametrize("missing", ["adapter_model.safetensors", "adapter_config.json"])
def test_a_missing_adapter_file_is_named(tmp_path, missing):
    identity = _adapter(tmp_path)
    (tmp_path / missing).unlink()
    result = _check(tmp_path, adapter_revision=identity)
    assert result["errors"] == [f"adapter folder is missing {missing}"]


def test_a_changed_weight_file_no_longer_matches_its_identity(tmp_path):
    identity = _adapter(tmp_path)
    assert _check(tmp_path, adapter_revision=identity)["verified"] is True
    (tmp_path / "adapter_model.safetensors").write_bytes(b"other weights")
    result = _check(tmp_path, adapter_revision=identity)
    assert result["verified"] is False
    assert BUNDLE_MISMATCH in result["errors"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"adapter_revision": HUB_REVISION},
        {"adapter_revision": "main", "adapter_repo": "owner/adapter"},
        {"adapter_revision": HUB_REVISION[:12], "adapter_repo": "owner/adapter"},
    ],
    ids=["no-identity", "hub-commit-without-repo", "branch-name", "short-hash"],
)
def test_an_adapter_needs_a_pinned_identity(tmp_path, kwargs):
    _adapter(tmp_path)
    result = _check(tmp_path, **kwargs)
    assert result["verified"] is False
    assert NO_IDENTITY in result["errors"]


def test_a_hub_commit_passes_when_the_pinned_files_match(tmp_path, monkeypatch):
    local, reference = tmp_path / "local", tmp_path / "reference"
    _adapter(local)
    _adapter(reference)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(reference / kwargs["filename"])

    monkeypatch.setattr("tunecheck.training.provenance.hf_hub_download", download)
    result = _check(local, adapter_repo="owner/adapter", adapter_revision=HUB_REVISION)
    assert result["verified"] is True
    assert {(c["repo_id"], c["filename"], c["revision"]) for c in calls} == {
        ("owner/adapter", "adapter_model.safetensors", HUB_REVISION),
        ("owner/adapter", "adapter_config.json", HUB_REVISION),
    }


def test_a_hub_commit_blocks_when_a_pinned_file_differs(tmp_path, monkeypatch):
    local, reference = tmp_path / "local", tmp_path / "reference"
    _adapter(local)
    _adapter(reference)
    (reference / "adapter_model.safetensors").write_bytes(b"published weights")
    monkeypatch.setattr(
        "tunecheck.training.provenance.hf_hub_download",
        lambda **kwargs: str(reference / kwargs["filename"]),
    )
    result = _check(local, adapter_repo="owner/adapter", adapter_revision=HUB_REVISION)
    assert result["errors"] == ["adapter_model.safetensors differs from the immutable Hub revision"]


def test_a_failed_hub_download_is_an_error_that_discloses_nothing(tmp_path, monkeypatch):
    _adapter(tmp_path)

    def download(**kwargs):
        raise RuntimeError("401 for token hf_SECRET")

    monkeypatch.setattr("tunecheck.training.provenance.hf_hub_download", download)
    result = _check(tmp_path, adapter_repo="owner/adapter", adapter_revision=HUB_REVISION)
    assert result["errors"] == ["adapter folder evidence unavailable or malformed (RuntimeError)"]
    assert "SECRET" not in str(result)


@pytest.mark.parametrize(
    "field,value,valid",
    [
        ("base_model_name_or_path", "Qwen/Qwen3-4B", False),
        ("base_model_name_or_path", MODEL, True),
        ("revision", "c" * 40, False),
        ("revision", "main", False),
        ("revision", REVISION, True),
        ("revision", None, True),
    ],
)
def test_the_adapter_config_must_name_the_base_model_and_revision(tmp_path, field, value, valid):
    config = {"base_model_name_or_path": MODEL, "revision": REVISION}
    config[field] = value
    identity = _adapter(tmp_path, config)
    result = _check(tmp_path, adapter_revision=identity)
    assert result["verified"] is valid
    if not valid:
        assert any(
            "adapter configuration identifies a different base" in e for e in result["errors"]
        )


def test_a_broken_adapter_config_is_an_error_not_an_exception(tmp_path):
    _adapter(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{not json")
    result = _check(tmp_path, adapter_revision=f"sha256:{adapter_digest(tmp_path)}")
    assert result["errors"] == [
        "adapter folder evidence unavailable or malformed (JSONDecodeError)"
    ]


@pytest.mark.parametrize(
    "case",
    ["clean", "inert", "tokenizer", "nested", "wrong-digest", "wrong-base", "wrong-revision"],
)
def test_it_gives_the_same_verdict_as_collect_provenance_on_the_same_folder(tmp_path, case):
    config = {"base_model_name_or_path": MODEL, "revision": REVISION}
    if case == "wrong-base":
        config["base_model_name_or_path"] = "Qwen/Qwen3-4B"
    if case == "wrong-revision":
        config["revision"] = "c" * 40
    identity = _adapter(tmp_path, config)
    if case == "inert":
        (tmp_path / "smoke-result.json").write_text("{}")
    if case == "tokenizer":
        (tmp_path / "tokenizer.json").write_text("x")
    if case == "nested":
        (tmp_path / "nested").mkdir()
    if case == "wrong-digest":
        identity = "sha256:" + "0" * 64
    folder = _check(tmp_path, adapter_revision=identity)
    served = _served(tmp_path, identity)
    assert folder["verified"] is served["verified"] is (case in ("clean", "inert"))
    assert folder["errors"] == served["errors"]
    for key in ("adapter_files_sha256", "adapter_bundle_sha256", "adapter_training_metadata"):
        assert folder["evidence"][key] == served["evidence"][key]
