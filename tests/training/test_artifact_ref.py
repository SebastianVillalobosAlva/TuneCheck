"""Training's adapter digest fits the ArtifactRef contract it will produce."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tunecheck.contracts import ArtifactRef
from tunecheck.training.provenance import BASE_REVISION, adapter_digest


def _adapter_ref(content_digest: str) -> ArtifactRef:
    return ArtifactRef(
        kind="adapter",
        repo_id="Verness/tunecheck-qlora-smoke",
        revision="afff4af9c29ee20a1ff99cd959fcfd25e3b4c5ca",
        content_digest=content_digest,
        base_model="Qwen/Qwen3-8B",
        base_revision=BASE_REVISION,
    )


def _write_adapter(path: Path) -> None:
    (path / "adapter_model.safetensors").write_bytes(b"weights")
    (path / "adapter_config.json").write_text(json.dumps({"r": 8}))


def test_prefixed_adapter_digest_builds_a_ref(tmp_path: Path) -> None:
    _write_adapter(tmp_path)
    ref = _adapter_ref(f"sha256:{adapter_digest(tmp_path)}")
    assert ref.content_digest.removeprefix("sha256:") == adapter_digest(tmp_path)


def test_bare_adapter_digest_is_refused(tmp_path: Path) -> None:
    # adapter_digest returns bare hex; the contract needs the "sha256:" prefix.
    _write_adapter(tmp_path)
    with pytest.raises(ValidationError):
        _adapter_ref(adapter_digest(tmp_path))
