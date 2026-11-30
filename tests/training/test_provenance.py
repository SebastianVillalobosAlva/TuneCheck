"""Wrong provenance must block even when an endpoint looks healthy."""

import json

import httpx
import pytest

from tunecheck.training.pilot import PILOT_VERSION
from tunecheck.training.provenance import collect_provenance

REVISION = "a" * 40
ADAPTER_REVISION = "b" * 40
MODEL = "Qwen/Qwen3-8B"


def _client(overrides=None):
    responses = {
        "/version": {"version": "0.32.0"},
        "/v1/models": {"data": [{"id": MODEL, "root": MODEL, "parent": None}]},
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
    responses.update(overrides or {})
    return httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=responses[req.url.path]))
    )


def _collect(client, **kwargs):
    options = dict(
        base_url="http://localhost:8000/v1",
        model_id=MODEL,
        runtime="vllm-0.32.0",
        precision="bf16",
        base_revision=REVISION,
        client=client,
    )
    options.update(kwargs)
    return collect_provenance(**options)


def test_verified_base():
    with _client() as client:
        result = _collect(client)
    assert result["verified"] is True
    assert result["errors"] == []


@pytest.mark.parametrize("runtime", ["0.32.0", "vllm-0.32.0", "vllm 0.32.0", "vllm==0.32.0"])
def test_runtime_aliases_have_one_canonical_evidence_value(runtime):
    with _client() as client:
        result = _collect(client, runtime=runtime)
    assert result["verified"] is True
    assert result["evidence"]["runtime"] == "vllm-0.32.0"


@pytest.mark.parametrize("revision", ["main", "a" * 39, "a" * 41, "z" * 40, REVISION])
def test_requested_base_revision_must_be_immutable_even_when_server_matches(revision):
    config = {"model": MODEL, "revision": revision, "dtype": "torch.bfloat16", "quantization": None}
    with _client({"/server_info": {"vllm_config": {"model_config": config}}}) as client:
        result = _collect(client, base_revision=revision)
    assert result["verified"] is (revision == REVISION)
    if revision != REVISION:
        assert "base revision must be an immutable 40-character commit" in result["errors"]


def _candidate(tmp_path, config=None):
    from tunecheck.training.provenance import adapter_digest

    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    (tmp_path / "adapter_config.json").write_text(
        json.dumps(config or {"base_model_name_or_path": MODEL, "revision": REVISION})
    )
    models = {
        "data": [
            {"id": MODEL, "root": MODEL, "parent": None},
            {"id": "candidate", "root": str(tmp_path.resolve()), "parent": MODEL},
        ]
    }
    kwargs = dict(
        candidate_model_id="candidate",
        adapter_path=tmp_path,
        adapter_revision=f"sha256:{adapter_digest(tmp_path)}",
    )
    return models, kwargs


@pytest.mark.parametrize("root", ["exact", "different", "relative"])
def test_candidate_root_must_identify_the_exact_local_directory(tmp_path, root):
    models, kwargs = _candidate(tmp_path)
    if root == "different":
        models["data"][1]["root"] = str(tmp_path.parent / "different")
    elif root == "relative":
        models["data"][1]["root"] = tmp_path.name
    with _client({"/v1/models": models}) as client:
        result = _collect(client, **kwargs)
    assert result["verified"] is (root == "exact")
    if root != "exact":
        assert "served adapter root does not match the local adapter directory" in result["errors"]


@pytest.mark.parametrize(
    "field,value,valid",
    [
        ("base_model_name_or_path", "wrong/model", False),
        ("base_model_name_or_path", MODEL, True),
        ("revision", "b" * 40, False),
        ("revision", "main", False),
        ("revision", REVISION, True),
        ("revision", None, True),
    ],
)
def test_adapter_config_claims_are_checked_even_with_a_matching_bundle_hash(
    tmp_path, field, value, valid
):
    config = {"base_model_name_or_path": MODEL, "revision": REVISION}
    config[field] = value
    models, kwargs = _candidate(tmp_path, config)
    with _client({"/v1/models": models}) as client:
        result = _collect(client, **kwargs)
    assert result["verified"] is valid
    if not valid:
        assert any(
            "adapter configuration identifies a different base" in e for e in result["errors"]
        )


@pytest.mark.parametrize(
    "extra,valid",
    [
        (None, True),
        ("README.md", True),
        ("smoke-result.json", True),
        ("tokenizer_config.json", False),
        ("chat_template.jinja", False),
        ("special_tokens_map.json", False),
        ("nested", False),
    ],
)
def test_unhashed_serving_files_cannot_hide_behind_verified_adapter_bytes(tmp_path, extra, valid):
    models, kwargs = _candidate(tmp_path)
    if extra == "nested":
        (tmp_path / extra).mkdir()
    elif extra:
        (tmp_path / extra).write_text("{}")
    with _client({"/v1/models": models}) as client:
        result = _collect(client, **kwargs)
    assert result["verified"] is valid
    if not valid:
        assert "adapter directory contains unexpected files or directories" in result["errors"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("revision", "main"),
        ("dtype", "torch.float16"),
        ("quantization", "bitsandbytes"),
        ("model", "wrong/model"),
    ],
)
def test_wrong_server_config_blocks(field, value):
    config = {"model": MODEL, "revision": REVISION, "dtype": "torch.bfloat16", "quantization": None}
    config[field] = value
    with _client({"/server_info": {"vllm_config": {"model_config": config}}}) as client:
        assert _collect(client)["verified"] is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"/version": {"version": "0.31.0"}},
        {"/v1/models": {"data": []}},
        {"/server_info": {}},
    ],
)
def test_missing_or_wrong_evidence_blocks(overrides):
    with _client(overrides) as client:
        assert _collect(client)["verified"] is False


def test_candidate_config_tampering_and_parent_mismatch_block(tmp_path, monkeypatch):
    local = tmp_path / "local"
    reference = tmp_path / "reference"
    for path in [local, reference]:
        path.mkdir()
        (path / "adapter_model.safetensors").write_bytes(b"weights")
        (path / "adapter_config.json").write_text(
            json.dumps(
                {
                    "base_model_name_or_path": MODEL,
                    "revision": REVISION,
                }
            )
        )
    monkeypatch.setattr(
        "tunecheck.training.provenance.hf_hub_download",
        lambda **kwargs: str(reference / kwargs["filename"]),
    )
    models = {
        "data": [
            {"id": MODEL, "root": MODEL, "parent": None},
            {"id": "candidate", "root": str(local), "parent": MODEL},
        ]
    }
    kwargs = dict(
        candidate_model_id="candidate",
        adapter_path=local,
        adapter_repo="owner/adapter",
        adapter_revision=ADAPTER_REVISION,
    )
    with _client({"/v1/models": models}) as client:
        result = _collect(client, **kwargs)
        assert result["verified"] is True
        assert set(result["evidence"]["adapter_files_sha256"]) == {
            "adapter_model.safetensors",
            "adapter_config.json",
        }
        (local / "adapter_config.json").write_text('{"r": 99}')
        assert _collect(client, **kwargs)["verified"] is False
        (local / "adapter_config.json").write_bytes(
            (reference / "adapter_config.json").read_bytes()
        )
        models["data"][1]["parent"] = "wrong-model"
        assert _collect(client, **kwargs)["verified"] is False


def test_bundle_identity_covers_weights_and_config(tmp_path):
    from tunecheck.training.provenance import adapter_digest

    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": MODEL}))
    identity = f"sha256:{adapter_digest(tmp_path)}"
    models = {
        "data": [
            {"id": MODEL, "root": MODEL, "parent": None},
            {"id": "candidate", "root": str(tmp_path), "parent": MODEL},
        ]
    }
    with _client({"/v1/models": models}) as client:
        kwargs = dict(
            candidate_model_id="candidate", adapter_path=tmp_path, adapter_revision=identity
        )
        assert _collect(client, **kwargs)["verified"] is True
        (tmp_path / "adapter_model.safetensors").write_bytes(b"wrong weights")
        assert _collect(client, **kwargs)["verified"] is False


def test_endpoint_error_is_recorded_without_disclosing_response():
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(500, text="SECRET"))
    ) as client:
        result = _collect(client)
    assert result["verified"] is False
    assert "SECRET" not in str(result)


@pytest.mark.parametrize("tamper", [None, "hash", "revision", "base", "malformed"])
def test_training_declaration_is_bound_to_artifacts_and_cannot_override_server(tmp_path, tamper):
    from tunecheck.training.provenance import _file_hashes, adapter_digest

    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": MODEL}))
    identity = f"sha256:{adapter_digest(tmp_path)}"
    metadata = {
        "base_model": MODEL,
        "base_revision": REVISION,
        "adapter_revision": identity,
        "adapter_files_sha256": _file_hashes(tmp_path),
        "training_quantization": "nf4+double-quant",
        "precision": "FAKE",
        "runtime": "FAKE",
        "adapter_merged": True,
        "verified": True,
    }
    if tamper == "hash":
        metadata["adapter_files_sha256"]["adapter_config.json"] = "wrong"
    if tamper == "revision":
        metadata["adapter_revision"] = "sha256:wrong"
    if tamper == "base":
        metadata["base_revision"] = "wrong"
    (tmp_path / "smoke-result.json").write_text(
        "broken JSON" if tamper == "malformed" else json.dumps(metadata)
    )
    models = {
        "data": [
            {"id": MODEL, "root": MODEL, "parent": None},
            {"id": "candidate", "root": str(tmp_path), "parent": MODEL},
        ]
    }
    with _client({"/v1/models": models}) as client:
        result = _collect(
            client, candidate_model_id="candidate", adapter_path=tmp_path, adapter_revision=identity
        )
    evidence = result["evidence"]
    assert result["verified"] is True  # Serving evidence is independent of training declarations.
    assert evidence["runtime"] == "vllm-0.32.0"
    assert evidence["precision"] == "torch.bfloat16"
    assert evidence["adapter_merged"] is False
    assert evidence["adapter_training_metadata"]["verified"] is False
    assert evidence["adapter_training_metadata"]["source"] == "smoke-result.json"
    if tamper is None:
        assert evidence["adapter_training_quantization"] == "nf4+double-quant"
        assert evidence["adapter_training_metadata"]["status"] == "unverified_declaration"
        assert evidence["adapter_training_metadata"]["matched_by"] == "adapter_revision"
    else:
        assert evidence["adapter_training_quantization"] is None
        assert evidence["adapter_training_metadata"]["status"] == "rejected"


def _october_adapter(tmp_path):
    """An adapter folder with the October 2026 smoke-result.json key layout."""
    import hashlib

    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": MODEL}))
    weights = hashlib.sha256(b"weights").hexdigest()
    return {
        "base_model": MODEL,
        "steps": 4,
        "losses": [5.82, 5.81, 5.23, 4.20],
        "elapsed_s": 5.24,
        "peak_gpu_memory_mib": 8394,
        "adapter_sha256": weights,
        "recipe": {"quantization": "nf4+double-quant", "compute_dtype": "bf16", "lora_r": 8},
    }


def _collect_adapter(tmp_path, metadata_text):
    from tunecheck.training.provenance import adapter_digest

    (tmp_path / "smoke-result.json").write_text(metadata_text)
    models = {
        "data": [
            {"id": MODEL, "root": MODEL, "parent": None},
            {"id": "candidate", "root": str(tmp_path), "parent": MODEL},
        ]
    }
    identity = f"sha256:{adapter_digest(tmp_path)}"
    with _client({"/v1/models": models}) as client:
        return _collect(
            client, candidate_model_id="candidate", adapter_path=tmp_path, adapter_revision=identity
        )


def test_an_october_smoke_result_declares_its_recipe_quantization(tmp_path):
    result = _collect_adapter(tmp_path, json.dumps(_october_adapter(tmp_path)))
    evidence = result["evidence"]
    assert result["verified"] is True
    assert evidence["adapter_training_quantization"] == "nf4+double-quant"
    assert evidence["adapter_training_metadata"] == {
        "source": "smoke-result.json",
        "status": "unverified_declaration",
        "verified": False,
        "matched_by": "adapter_sha256",
    }


def _october_tamper(metadata, tamper):
    if tamper == "other weights":
        metadata["adapter_sha256"] = "0" * 64
    elif tamper == "other base model":
        metadata["base_model"] = "Qwen/Qwen3-4B"
    elif tamper == "no base model":
        del metadata["base_model"]
    elif tamper == "other base revision":
        metadata["base_revision"] = "c" * 40
    elif tamper == "recipe not a dict":
        metadata["recipe"] = "nf4+double-quant"
    elif tamper == "no recipe":
        del metadata["recipe"]
    elif tamper == "quantization not a string":
        metadata["recipe"]["quantization"] = 4
    elif tamper == "empty quantization":
        metadata["recipe"]["quantization"] = ""
    elif tamper == "quantization too long":
        metadata["recipe"]["quantization"] = "n" * 81
    elif tamper == "wrong adapter_revision":
        metadata["adapter_revision"] = "sha256:" + "0" * 64
    elif tamper == "null adapter_revision":
        metadata["adapter_revision"] = None


@pytest.mark.parametrize(
    "tamper",
    [
        "other weights",
        "other base model",
        "no base model",
        "other base revision",
        "recipe not a dict",
        "no recipe",
        "quantization not a string",
        "empty quantization",
        "quantization too long",
        "wrong adapter_revision",
        "null adapter_revision",
    ],
)
def test_older_keys_that_do_not_tie_to_the_served_adapter_are_rejected(tmp_path, tamper):
    metadata = _october_adapter(tmp_path)
    _october_tamper(metadata, tamper)
    result = _collect_adapter(tmp_path, json.dumps(metadata))
    evidence = result["evidence"]
    assert result["verified"] is True  # Serving evidence is independent of training declarations.
    assert evidence["adapter_training_quantization"] is None
    assert evidence["adapter_training_metadata"]["status"] == "rejected"
    assert "matched_by" not in evidence["adapter_training_metadata"]


@pytest.mark.parametrize("text", ["[]", '"nf4+double-quant"', "null", "4"])
def test_a_smoke_result_that_is_not_an_object_is_rejected(tmp_path, text):
    _october_adapter(tmp_path)
    result = _collect_adapter(tmp_path, text)
    assert result["verified"] is True
    assert result["evidence"]["adapter_training_quantization"] is None
    assert result["evidence"]["adapter_training_metadata"]["status"] == "rejected"


def test_pilot_version_marks_the_october_metadata_rule():
    # Reports made before provenance read the October keys say training-pilot-8 or earlier.
    assert PILOT_VERSION == "training-pilot-9"
