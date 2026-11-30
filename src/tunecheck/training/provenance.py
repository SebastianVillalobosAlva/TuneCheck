"""Check live serving claims and identify the complete local adapter artifact.

The server's configuration is evidence of its loaded configuration, not an
independent measurement of GPU arithmetic or of the server's trustworthiness.
check_adapter_folder applies the adapter folder rule with no server, so a bad
folder can be refused before a run is approved; collect_provenance applies the
same rule to the served folder.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import httpx

BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
# These two optional files cannot change vLLM's adapter or tokenizer behavior.
ADAPTER_INERT_FILES = ("README.md", "smoke-result.json")
_MAX_LABEL = 80


def _file_hashes(path: Path) -> dict[str, str]:
    return {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in ADAPTER_FILES}


def _bundle_digest(hashes: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _label(
    value: Any,
) -> str | None:
    return value if isinstance(value, str) and 0 < len(value) <= _MAX_LABEL else None


def _declared_quantization(
    metadata: dict[str, Any],
    hashes: dict[str, str],
    base_revision: str,
    model_id: str,
) -> tuple[str | None, str | None]:
    """Return the declared training quantization and the key that tied it to these files.

    Current files carry adapter_revision (the bundle digest of weights and
    configuration), adapter_files_sha256, base_revision, and
    training_quantization. Older files, such as the October 2026 smoke run's,
    carry only adapter_sha256 (the weights file) and recipe.quantization, and
    no base revision. Both must name the served base model. A file with
    adapter_revision never falls back to the older keys.
    """
    if metadata.get("base_model") != model_id:
        return None, None
    if "adapter_revision" in metadata:
        if (
            metadata.get("adapter_files_sha256") != hashes
            or metadata["adapter_revision"] != f"sha256:{_bundle_digest(hashes)}"
            or metadata.get("base_revision") != base_revision
        ):
            return None, None
        label = _label(metadata.get("training_quantization"))
        return label, "adapter_revision" if label else None
    recipe = metadata.get("recipe")
    if (
        metadata.get("adapter_sha256") != hashes["adapter_model.safetensors"]
        or metadata.get("base_revision", base_revision) != base_revision
        or not isinstance(recipe, dict)
    ):
        return None, None
    label = _label(recipe.get("quantization"))
    return label, "adapter_sha256" if label else None


def _training_declaration(
    path: Path,
    hashes: dict[str, str],
    base_revision: str,
    model_id: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "adapter_training_quantization": None,
        "adapter_training_metadata": {"status": "missing", "verified": False},
    }
    metadata_path = path / "smoke-result.json"
    if not metadata_path.exists():
        return result
    result["adapter_training_metadata"] = {
        "source": "smoke-result.json",
        "status": "rejected",
        "verified": False,
    }
    try:
        metadata = json.loads(metadata_path.read_text())
        if not isinstance(metadata, dict):
            return result
        quantization, matched_by = _declared_quantization(metadata, hashes, base_revision, model_id)
        if quantization is None:
            return result
        result["adapter_training_quantization"] = quantization
        result["adapter_training_metadata"]["status"] = "unverified_declaration"
        result["adapter_training_metadata"]["matched_by"] = matched_by
    except (OSError, ValueError, AttributeError):
        pass
    return result


def hf_hub_download(
    *,
    repo_id: str,
    filename: str,
    revision: str,
) -> str:
    """Fetch a pinned adapter file only when Hub verification is requested."""
    from huggingface_hub import hf_hub_download as download

    return download(repo_id=repo_id, filename=filename, revision=revision)


def _check_adapter(
    models: list[dict[str, Any]],
    model_id: str,
    candidate_model_id: str,
    adapter_path: Path | None,
    adapter_repo: str | None,
    adapter_revision: str | None,
    base_revision: str,
    evidence: dict[str, Any],
    errors: list[str],
) -> None:
    candidate = next((item for item in models if item.get("id") == candidate_model_id), {})
    if candidate.get("parent") != model_id:
        errors.append("served adapter parent does not match the requested base model")
    if adapter_path is None:
        errors.append("a local adapter directory is required to verify served artifact bytes")
        return
    path = adapter_path.resolve(strict=True)
    if candidate.get("root") != str(path):
        errors.append("served adapter root does not match the local adapter directory")
    _check_folder(path, model_id, adapter_repo, adapter_revision, base_revision, evidence, errors)


def _check_folder(
    path: Path,
    model_id: str,
    adapter_repo: str | None,
    adapter_revision: str | None,
    base_revision: str,
    evidence: dict[str, Any],
    errors: list[str],
) -> None:
    """Check a resolved adapter folder's files, identity and config, with no server.

    The one folder rule for both collect_provenance and check_adapter_folder.
    A missing adapter file raises FileNotFoundError; callers turn it into an error.
    """
    allowed = set(ADAPTER_FILES + ADAPTER_INERT_FILES)
    if any(item.name not in allowed or not item.is_file() for item in path.iterdir()):
        errors.append("adapter directory contains unexpected files or directories")
    hashes = _file_hashes(path)
    digest = _bundle_digest(hashes)
    evidence.update(adapter_files_sha256=hashes, adapter_bundle_sha256=digest)
    if adapter_revision and adapter_revision.startswith("sha256:"):
        if adapter_revision != f"sha256:{digest}":
            errors.append("adapter bundle digest does not match both local files")
    elif adapter_repo and re.fullmatch(r"[0-9a-f]{40}", adapter_revision or ""):
        for name, local_hash in hashes.items():
            reference = Path(
                hf_hub_download(repo_id=adapter_repo, filename=name, revision=adapter_revision)
            )
            if hashlib.sha256(reference.read_bytes()).hexdigest() != local_hash:
                errors.append(f"{name} differs from the immutable Hub revision")
    else:
        errors.append("adapter requires a bundle SHA256 or a repo and immutable Hub revision")
    config = json.loads((path / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") != model_id:
        errors.append("adapter configuration identifies a different base model")
    if config.get("revision") not in (None, base_revision):
        errors.append("adapter configuration identifies a different base revision")
    evidence["adapter_training_base_revision"] = config.get("revision")
    evidence.update(_training_declaration(path, hashes, base_revision, model_id))


def adapter_digest(path: Path) -> str:
    """Return the SHA256 identity covering adapter weights and configuration."""
    return _bundle_digest(_file_hashes(path))


def check_adapter_folder(
    adapter_path: Path,
    *,
    model_id: str,
    adapter_revision: str | None = None,
    adapter_repo: str | None = None,
    base_revision: str = BASE_REVISION,
) -> dict[str, Any]:
    """Check an adapter folder before it is served, with no model server.

    Use it to refuse a bad adapter folder early, for example before a person is
    asked to approve a run. It applies the same folder rule collect_provenance
    applies to a served adapter, so a folder that passes here fails there only
    for server reasons (the served root, parent, base model, runtime, precision).
    It does not replace collect_provenance, which must still run against the
    live server.

    The rule: the folder holds adapter_model.safetensors and adapter_config.json,
    plus README.md and smoke-result.json if present, and nothing else; the two
    adapter files match adapter_revision (a `sha256:<bundle digest>`, or a
    40-character Hub commit together with adapter_repo, which downloads the
    pinned files to compare); and adapter_config.json names model_id and, if it
    names a revision, base_revision.

    Args:
        adapter_path: The folder vLLM will serve the adapter from.
        model_id: The base model the adapter must be for, e.g. Qwen/Qwen3-8B.
        adapter_revision: `sha256:<bundle digest>`, or a 40-hex Hub commit.
        adapter_repo: The Hub repo, needed only with a Hub commit.
        base_revision: The base model's Hub commit the adapter must not contradict.

    Returns:
        {"verified": bool, "errors": [...], "evidence": {...}}, the shape
        collect_provenance returns. A missing or unreadable folder, a missing
        adapter file, or a failed Hub download is an error, never an exception;
        an error names only the exception type, so Hub errors cannot leak secrets.
    """
    evidence: dict[str, Any] = {}
    errors: list[str] = []
    try:
        path = adapter_path.resolve(strict=True)
        if not path.is_dir():
            errors.append("adapter path is not a directory")
        elif missing := [name for name in ADAPTER_FILES if not (path / name).is_file()]:
            errors.append(f"adapter folder is missing {', '.join(missing)}")
        else:
            _check_folder(
                path, model_id, adapter_repo, adapter_revision, base_revision, evidence, errors
            )
    except Exception as exc:
        errors.append(f"adapter folder evidence unavailable or malformed ({type(exc).__name__})")
    return {"verified": not errors, "errors": errors, "evidence": evidence}


def collect_provenance(
    *,
    base_url: str,
    model_id: str,
    runtime: str,
    precision: str,
    base_revision: str = BASE_REVISION,
    candidate_model_id: str | None = None,
    adapter_path: Path | None = None,
    adapter_repo: str | None = None,
    adapter_revision: str | None = None,
    client: httpx.Client | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Return live configuration evidence and blocking errors for unverified claims.

    Adapter bytes are checked on the same host as the local serving endpoint.
    The directory may contain only the hashed weights and configuration, plus
    inert README.md and smoke-result.json files. Extra tokenizer, template, or
    other files block verification because they are outside that identity.
    Only allowlisted configuration fields are kept; server environment data is
    discarded. Unavailable or incomplete evidence is a failure, never a pass.
    The verified flag covers serving configuration and artifact identity only.
    Training metadata remains an explicitly unverified local declaration.
    """
    evidence: dict[str, Any] = {"adapter_merged": False}
    errors: list[str] = []
    owned = client is None
    http = client or httpx.Client()
    try:
        root = base_url.rstrip("/").removesuffix("/v1")
        responses = []
        for endpoint in ("/version", "/v1/models", "/server_info?config_format=json"):
            response = http.get(root + endpoint, timeout=timeout_s)
            response.raise_for_status()
            value = response.json()
            json.dumps(value, allow_nan=False)
            responses.append(value)
        version, listing, info = responses
        config = info["vllm_config"]["model_config"]
        evidence.update(
            runtime=f"vllm-{version['version']}",
            base_model=config.get("model"),
            base_revision=config.get("revision"),
            precision=config.get("dtype"),
            quantization=config.get("quantization"),
        )
        if runtime not in {
            version["version"],
            evidence["runtime"],
            f"vllm {version['version']}",
            f"vllm=={version['version']}",
        }:
            errors.append("runtime does not match the live server version")
        if not re.fullmatch(r"[0-9a-f]{40}", base_revision):
            errors.append("base revision must be an immutable 40-character commit")
        if config.get("revision") != base_revision or config.get("model") != model_id:
            errors.append("live base model or revision does not match the requested model")
        expected_dtype = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}.get(precision)
        if (
            expected_dtype is None
            or str(config.get("dtype")).removeprefix("torch.") != expected_dtype
        ):
            errors.append("precision does not match the live server configuration")
        if "quantization" not in config or config["quantization"] is not None:
            errors.append("serving quantization is missing or incompatible with full precision")
        models = listing["data"]
        base = next((item for item in models if item.get("id") == model_id), {})
        if base.get("root") != model_id or base.get("parent") is not None:
            errors.append("requested base model is not served as the expected base")
        if candidate_model_id:
            _check_adapter(
                models,
                model_id,
                candidate_model_id,
                adapter_path,
                adapter_repo,
                adapter_revision,
                base_revision,
                evidence,
                errors,
            )
    except Exception as exc:
        # Avoid including exception bodies/URLs: authenticated Hub errors may contain secrets.
        errors.append(f"provenance evidence unavailable or malformed ({type(exc).__name__})")
    finally:
        if owned:
            http.close()
    return {"verified": not errors, "errors": errors, "evidence": evidence}
