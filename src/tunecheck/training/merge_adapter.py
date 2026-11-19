"""Merge a LoRA adapter into its base model's weights, for Audit's ModelLens probe.

The probe reads activations in Transformers, so it needs one plain model, not a
base model with a PEFT adapter on top: a PEFT-wrapped model prefixes module
names (base_model.model.model.layers...), and ModelLens then finds no layers
(plan section 8). merge_adapter folds the adapter into the base weights with
merge_and_unload, checks the result, and saves it with a manifest that records
every version.

Checks, each of which refuses the merge with a clear error:

- the adapter folder holds only the adapter files, and its digest matches the
  one the caller expects;
- the adapter's config names the requested base model and revision;
- the adapter changes some weight (a LoRA B matrix that is all zero merges to
  the base model);
- after merging, no module name holds "lora" or "base_model", and ModelLens
  lists at least one layer;
- the merged model's logits on a fixed input are finite. Their largest
  difference from the unmerged model's logits is recorded, not judged.

A QLoRA adapter is trained against a 4-bit base. Merging it into bf16 weights
gives a model that differs slightly from the one used in training. The manifest
records both precisions; the audit's vLLM arms load the same adapter on bf16
weights, unmerged.

The output folder is written to a temporary sibling and renamed when complete,
so a failed merge leaves no half-written checkpoint. An existing folder is never
overwritten.
"""

import argparse
import hashlib
import json
import logging
import re
import shutil
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from tunecheck.training.provenance import ADAPTER_FILES, BASE_REVISION, adapter_digest

logger = logging.getLogger(__name__)

# Bump when a check below or the manifest's meaning changes.
MERGE_VERSION = "training-merge-2"
MANIFEST_FILE = "merge-manifest.json"
BASE_MODEL = "Qwen/Qwen3-8B"
DTYPES = ("bf16", "fp32")
_TRAINING_RESULT = "smoke-result.json"
_HUB_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_PROBE_TOKENS = 16
_MAX_LABEL = 80


def _torch_dtype(
    dtype: str,
) -> Any:
    import torch

    return {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]


def _check_adapter_dir(
    adapter_dir: Path,
    base_model: str,
    base_revision: str,
    expected_digest: str | None,
) -> str:
    allowed = {*ADAPTER_FILES, _TRAINING_RESULT, "README.md"}
    extra = sorted(item.name for item in adapter_dir.iterdir() if item.name not in allowed)
    if extra:
        raise ValueError(f"adapter folder holds files that are not adapter files: {extra}")
    digest = f"sha256:{adapter_digest(adapter_dir)}"
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"adapter digest {digest} does not match the expected {expected_digest}")
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") != base_model:
        raise ValueError(
            f"adapter was trained on {config.get('base_model_name_or_path')!r}, not {base_model!r}"
        )
    if config.get("revision") not in (None, base_revision):
        raise ValueError(f"adapter names base revision {config['revision']}, not {base_revision}")
    return digest


def _check_lora_changes_weights(
    adapter_dir: Path,
) -> int:
    from safetensors.torch import load_file

    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    lora_b = [tensor for name, tensor in tensors.items() if "lora_B" in name]
    if not lora_b:
        raise ValueError("adapter holds no LoRA B matrices")
    if all(not tensor.any() for tensor in lora_b):
        raise ValueError("adapter changes no weight: every LoRA B matrix is zero")
    return len(lora_b)


def _label(
    value: Any,
) -> str | None:
    return value if isinstance(value, str) and 0 < len(value) <= _MAX_LABEL else None


def _read_training_result(
    path: Path,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        result = json.loads(path.read_text())
    except ValueError:
        logger.warning("%s is not valid JSON; training quantization not recorded", path)
        return None
    return result if isinstance(result, dict) else None


def _training_quantization(
    adapter_dir: Path,
    digest: str,
    base_model: str,
) -> tuple[str | None, str | None]:
    """Return the training quantization and the key that tied it to this adapter.

    Current files name the adapter by its bundle digest (adapter_revision) and
    give training_quantization. Older files, such as the October 2026 smoke
    run's, name only the weights file (adapter_sha256) and give
    recipe.quantization, so they must also name the same base model. A file
    with adapter_revision never falls back to the older keys.
    """
    result = _read_training_result(adapter_dir / _TRAINING_RESULT)
    if result is None:
        return None, None
    if "adapter_revision" in result:
        if result["adapter_revision"] != digest:
            return None, None
        label = _label(result.get("training_quantization"))
        return label, "adapter_revision" if label else None
    weights = (adapter_dir / "adapter_model.safetensors").read_bytes()
    recipe = result.get("recipe")
    if (
        result.get("adapter_sha256") != hashlib.sha256(weights).hexdigest()
        or result.get("base_model") != base_model
        or not isinstance(recipe, dict)
    ):
        return None, None
    label = _label(recipe.get("quantization"))
    return label, "adapter_sha256" if label else None


def _logits(
    model: Any,
) -> Any:
    import torch

    tokens = min(_PROBE_TOKENS, model.config.vocab_size)
    with torch.no_grad():
        return model(input_ids=torch.arange(tokens).unsqueeze(0)).logits.float()


def _check_merged(
    merged: Any,
) -> list[str]:
    from modellens import ModelLens

    wrapped = [name for name, _ in merged.named_modules() if "lora" in name or "base_model" in name]
    if wrapped:
        raise ValueError(f"merged model still has adapter modules: {wrapped[:3]}")
    layers = ModelLens(merged).layer_names()
    if not layers:
        raise ValueError("ModelLens finds no layers in the merged model")
    return layers


def _file_digests(
    folder: Path,
) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.iterdir())
        if path.is_file()
    }


def _merge_into(
    staging: Path,
    adapter_dir: Path,
    base_model: str,
    base_revision: str,
    dtype: str,
) -> dict[str, Any]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        base_model, revision=base_revision, dtype=_torch_dtype(dtype), low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    before = _logits(model)
    merged = model.merge_and_unload()
    after = _logits(merged)
    if not bool(after.isfinite().all()):
        raise ValueError("merged model gives non-finite logits")
    layers = _check_merged(merged)
    merged.save_pretrained(str(staging), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=base_revision)
    tokenizer.save_pretrained(str(staging))
    return {
        "layer_count": len(layers),
        "merge_logit_max_abs_diff": float((after - before).abs().max()),
    }


def _manifest(
    staging: Path,
    digest: str,
    adapter_dir: Path,
    base_model: str,
    base_revision: str,
    dtype: str,
    fake: bool,
    checks: dict[str, Any],
) -> dict[str, Any]:
    files = _file_digests(staging)
    quantization, matched_by = _training_quantization(adapter_dir, digest, base_model)
    merged_digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {
        "merge_version": MERGE_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "fake": fake,
        "base_model": base_model,
        "base_revision": base_revision,
        "adapter_digest": digest,
        "adapter_training_quantization": quantization,
        "adapter_training_quantization_matched_by": matched_by,
        "adapter_merged": True,
        "merged_dtype": dtype,
        "merged_files_sha256": files,
        "merged_digest": f"sha256:{merged_digest}",
        "libraries": {name: version(name) for name in ("torch", "transformers", "peft")},
        **checks,
    }


def _tiny_base(
    base_dir: Path,
) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    words = ["[UNK]", "[PAD]", *(f"w{index}" for index in range(62))]
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, "[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    config = Qwen3Config(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    Qwen3ForCausalLM(config).save_pretrained(str(base_dir))
    tokenizer.save_pretrained(str(base_dir))


def _tiny_adapter(
    base_dir: Path,
    adapter_dir: Path,
) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(str(base_dir))
    # init_lora_weights=False gives a nonzero B matrix, as a trained adapter has.
    config = LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False
    )
    get_peft_model(base, config).save_pretrained(str(adapter_dir))


def merge_adapter(
    adapter_dir: Path,
    output_dir: Path,
    *,
    base_model: str = BASE_MODEL,
    base_revision: str = BASE_REVISION,
    expected_digest: str | None = None,
    adapter_repo: str | None = None,
    adapter_hub_revision: str | None = None,
    dtype: str = "bf16",
    fake: bool = False,
) -> dict[str, Any]:
    """Merge an adapter into its base model, check it, and save it with a manifest.

    Args:
        adapter_dir: Local folder with adapter_model.safetensors and adapter_config.json.
        output_dir: New folder for the merged model. Never overwritten.
        base_model: Hub id of the base model, which the adapter config must name.
        base_revision: Full Hub commit of the base model.
        expected_digest: The adapter's "sha256:<64 hex>" bundle digest, if known.
        adapter_repo: Hub repo the adapter came from, recorded in the manifest.
        adapter_hub_revision: Hub commit the adapter came from, recorded in the manifest.
        dtype: "bf16", the audit's precision, or "fp32".
        fake: True only for fake_merged_checkpoint's tiny model.

    Returns:
        The manifest, also saved as merge-manifest.json in output_dir.

    Raises:
        FileExistsError: output_dir exists.
        ValueError: A check in the module docstring fails, or an argument is malformed.
    """
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    if not _HUB_COMMIT.fullmatch(base_revision):
        raise ValueError("base_revision must be a full 40-character Hub commit")
    if adapter_hub_revision is not None and not _HUB_COMMIT.fullmatch(adapter_hub_revision):
        raise ValueError("adapter_hub_revision must be a full 40-character Hub commit")
    if expected_digest is not None and not _DIGEST.fullmatch(expected_digest):
        raise ValueError('expected_digest must be "sha256:" and 64 hex characters')
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; merged checkpoints are never overwritten")
    digest = _check_adapter_dir(adapter_dir, base_model, base_revision, expected_digest)
    lora_b_count = _check_lora_changes_weights(adapter_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent))
    try:
        checks = _merge_into(staging, adapter_dir, base_model, base_revision, dtype)
        manifest = _manifest(
            staging, digest, adapter_dir, base_model, base_revision, dtype, fake, checks
        )
        manifest.update(
            adapter_repo=adapter_repo,
            adapter_hub_revision=adapter_hub_revision,
            lora_b_matrices=lora_b_count,
        )
        (staging / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.rename(output_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    logger.info(f"Merged {digest} into {base_model} at {output_dir} ({dtype})")
    return manifest


def fake_merged_checkpoint(
    output_dir: Path,
) -> dict[str, Any]:
    """Build a tiny random Qwen3 model and adapter, and merge them with merge_adapter.

    The fake for Audit: a merged checkpoint with the real folder layout and
    manifest, small enough to develop the probe on a laptop with no download.
    Its weights are random, so its activations mean nothing. Its manifest says
    "fake": true and names a temporary base folder that no longer exists.

    Args:
        output_dir: New folder for the fake checkpoint.

    Returns:
        The manifest, also saved in output_dir.
    """
    import torch

    torch.manual_seed(6725)
    with tempfile.TemporaryDirectory() as scratch:
        base_dir, adapter_dir = Path(scratch) / "base", Path(scratch) / "adapter"
        _tiny_base(base_dir)
        _tiny_adapter(base_dir, adapter_dir)
        return merge_adapter(
            adapter_dir,
            output_dir,
            base_model=str(base_dir),
            base_revision="0" * 40,
            dtype="fp32",
            fake=True,
        )


def fetch_adapter(
    repo_id: str,
    revision: str,
    dest: Path,
) -> Path:
    """Download an adapter's files from a private Hub repo at one pinned commit.

    Args:
        repo_id: Hub repo, e.g. Verness/tunecheck-qlora-smoke. Needs HF_TOKEN for a private repo.
        revision: Full 40-character Hub commit. Branch names are refused, since they move.
        dest: New local folder for the files.

    Returns:
        dest, holding the adapter files and smoke-result.json when the repo has it.
    """
    if not _HUB_COMMIT.fullmatch(revision):
        raise ValueError("revision must be a full 40-character Hub commit")
    if dest.exists():
        raise FileExistsError(f"{dest} exists")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=[*ADAPTER_FILES, _TRAINING_RESULT],
        local_dir=str(dest),
    )
    shutil.rmtree(dest / ".cache", ignore_errors=True)
    return dest


def main() -> None:
    """Fetch an adapter at a pinned Hub commit, merge it, and save the checkpoint."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter-repo", required=True)
    parser.add_argument("--adapter-revision", required=True)
    parser.add_argument("--adapter-digest", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--base-revision", default=BASE_REVISION)
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        adapter_dir = fetch_adapter(args.adapter_repo, args.adapter_revision, Path(scratch) / "a")
        manifest = merge_adapter(
            adapter_dir,
            args.output_dir,
            base_model=args.base_model,
            base_revision=args.base_revision,
            expected_digest=args.adapter_digest,
            adapter_repo=args.adapter_repo,
            adapter_hub_revision=args.adapter_revision,
            dtype=args.dtype,
        )
    logger.info(json.dumps({key: manifest[key] for key in ("merged_digest", "layer_count")}))


if __name__ == "__main__":
    main()
