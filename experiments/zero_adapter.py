"""Build a zero adapter: the unchanged control for eval 2.

The regression-candidates plan (experiments/regression-candidates-plan.md, "Unchanged
control") makes the unchanged control a LoRA adapter whose B matrices are all zero. LoRA
adds B @ A to each weight it targets, so with B = 0 the adapter adds nothing and the
candidate should compute what the base does. It still goes through vLLM's LoRA path, like a
real candidate, so any lost case comes from serving and rerunning, not from training.

    uv run python -m experiments.zero_adapter --seed <seed> --out adapters/<name> \\
        --model-config /path/to/Qwen3-8B/config.json --base-revision <40 hex>

What it does:
- Reads the layer sizes from the base model's config.json, so no model weights are needed.
- Writes the two files vLLM and Training's checks accept: adapter_model.safetensors, and an
  adapter_config.json written by PEFT itself, so it has the same fields as a trained
  adapter's. Training's recipe: r=8, alpha=16, q_proj and v_proj (a test fails on drift).
- Fills each A matrix from the seed (PEFT's default kaiming-uniform start), so adapters
  built with different seeds have different bytes and hashes. Every B matrix is zero.
- Writes a build record next to the folder, never inside it, with the seed and the
  adapter_revision a served run will record, so results can be matched to the build.

Hiding: the builder is public and deterministic, so anyone who knows a seed can rebuild the
adapter and match its hash. Adapters meant to stay hidden (calibration, final) need seeds
nobody else knows, and their build records stay with the key holder, out of the repo. The
all-zero B matrices show to anyone who opens the weights; nothing can hide that.

What it does not do: check that vLLM serves it the same as the base. That is step A2 of the
plan, on the GPU (see experiments/eval2-pilot.md). Training's merge_adapter refuses a zero
adapter on purpose ("adapter changes no weight"), so it is never merged for the probe.
"""

import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig
from safetensors.torch import load_file, save_file

from tunecheck.training.provenance import adapter_digest

logger = logging.getLogger(__name__)

# 3: target_modules is saved in sorted order, so a rebuild from the same seed matches.
ZERO_ADAPTER_VERSION: int = 3
BASE_MODEL: str = "Qwen/Qwen3-8B"
# Training's recipe (tunecheck.training.smoke_qlora.RECIPE). Copied, not imported, because
# RECIPE is not in Training's public interface; tests/audit/test_zero_adapter.py fails if
# the two drift apart.
LORA_R: int = 8
LORA_ALPHA: int = 16
LORA_DROPOUT: float = 0.0
TARGET_MODULES: tuple[str, str] = ("q_proj", "v_proj")
_KEY = "base_model.model.model.layers.{layer}.self_attn.{module}.lora_{part}.weight"
_HUB_COMMIT = re.compile(r"[0-9a-f]{40}")


def _module_shapes(
    model_config: dict[str, Any],
) -> dict[str, tuple[int, int]]:
    """Return (in_features, out_features) for q_proj and v_proj, from a Qwen3 config."""
    hidden = model_config["hidden_size"]
    heads = model_config["num_attention_heads"]
    head_dim = model_config.get("head_dim") or hidden // heads
    kv_heads = model_config.get("num_key_value_heads") or heads
    return {"q_proj": (hidden, heads * head_dim), "v_proj": (hidden, kv_heads * head_dim)}


def _all_b_zero(
    weights: Path,
) -> bool:
    """Read the written file back: True if it has B matrices and every one is zero."""
    lora_b = [t for name, t in load_file(str(weights)).items() if "lora_B" in name]
    return bool(lora_b) and all(not t.any() for t in lora_b)


def _save_config(
    config: LoraConfig,
    out_dir: Path,
) -> None:
    """Save the config with PEFT, then sort target_modules.

    PEFT keeps target_modules as a set, so its saved order can differ from one Python
    process to the next, which would change the adapter's hash.
    """
    config.save_pretrained(str(out_dir))
    path = out_dir / "adapter_config.json"
    saved = json.loads(path.read_text())
    saved["target_modules"] = sorted(saved["target_modules"])
    # The same format PEFT writes, so only the order can change.
    path.write_text(json.dumps(saved, indent=2, sort_keys=True))


def zero_adapter_tensors(
    model_config: dict[str, Any],
    seed: int,
) -> dict[str, torch.Tensor]:
    """Build every LoRA tensor for one zero adapter.

    Args:
        model_config: The base model's config.json, as a dict.
        seed: Seeds the A matrices. B matrices are zero whatever the seed.

    Returns:
        PEFT-named tensors: a random A (r x in) and a zero B (out x r) per targeted module.

    Raises:
        KeyError: If the config lacks hidden_size, num_attention_heads or num_hidden_layers.
    """
    generator = torch.Generator().manual_seed(seed)
    shapes = _module_shapes(model_config)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(model_config["num_hidden_layers"]):
        for module in TARGET_MODULES:
            in_features, out_features = shapes[module]
            # PEFT's default A start: kaiming_uniform_ with a = sqrt(5), bound 1/sqrt(in).
            bound = 1 / math.sqrt(in_features)
            a = (torch.rand(LORA_R, in_features, generator=generator) * 2 - 1) * bound
            tensors[_KEY.format(layer=layer, module=module, part="A")] = a.contiguous()
            tensors[_KEY.format(layer=layer, module=module, part="B")] = torch.zeros(
                out_features, LORA_R
            )
    return tensors


def adapter_config(
    base_model: str,
    base_revision: str,
) -> LoraConfig:
    """The LoRA config, built by PEFT so its saved file has the fields a trained adapter's has."""
    return LoraConfig(
        base_model_name_or_path=base_model,
        revision=base_revision,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        target_modules=list(TARGET_MODULES),
        task_type="CAUSAL_LM",
        inference_mode=True,
    )


def build_zero_adapter(
    out_dir: Path,
    model_config: dict[str, Any],
    seed: int,
    base_revision: str,
    base_model: str = BASE_MODEL,
) -> dict[str, Any]:
    """Write a zero adapter to out_dir and its build record beside it.

    Args:
        out_dir: A folder that does not exist yet, or an empty one.
        model_config: The base model's config.json, as a dict.
        seed: Seeds the A matrices; use a different seed for each rerun.
        base_revision: The base model's 40-hex Hub commit, written into adapter_config.json.
        base_model: The base model's Hub id, written into adapter_config.json.

    Returns:
        The build record, also saved as <out_dir>.build.json.

    Raises:
        ValueError: If base_revision is not a 40-hex commit.
        FileExistsError: If out_dir is a file or holds files, or the build record exists.
    """
    if not _HUB_COMMIT.fullmatch(base_revision):
        raise ValueError(f"base_revision must be a 40-hex Hub commit, got {base_revision!r}")
    record_path = out_dir.with_name(out_dir.name + ".build.json")
    taken = out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))
    if taken or record_path.exists():
        raise FileExistsError(f"{out_dir} or {record_path} already exists; pick a new folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = zero_adapter_tensors(model_config, seed)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    _save_config(adapter_config(base_model, base_revision), out_dir)
    weights = out_dir / "adapter_model.safetensors"
    record = {
        "record": "zero adapter build (eval 2 unchanged control)",
        "zero_adapter_version": ZERO_ADAPTER_VERSION,
        "seed": seed,
        "base_model": base_model,
        "base_revision": base_revision,
        "lora_b_all_zero": _all_b_zero(weights),
        "tensors": len(tensors),
        # The identity a served run records as RunSettings.adapter_revision, so a row of the
        # harness's mechanism table can be matched to its seed.
        "adapter_revision": f"sha256:{adapter_digest(out_dir)}",
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    logger.info("wrote zero adapter %s (seed %d, %d tensors)", out_dir, seed, len(tensors))
    return record


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a zero adapter for eval 2.")
    parser.add_argument("--seed", type=int, required=True, help="Seeds the A matrices")
    parser.add_argument("--out", type=Path, required=True, help="New folder for the adapter")
    parser.add_argument(
        "--model-config", type=Path, required=True, help="The base model's config.json"
    )
    parser.add_argument("--base-model", default=BASE_MODEL, help="Base model Hub id")
    parser.add_argument("--base-revision", required=True, help="Base model's 40-hex Hub commit")
    return parser.parse_args()


def main() -> None:
    """Build one zero adapter from the command line."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args()
    model_config = json.loads(args.model_config.read_text())
    build_zero_adapter(args.out, model_config, args.seed, args.base_revision, args.base_model)


if __name__ == "__main__":
    main()
