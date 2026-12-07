"""Build a zero adapter in a Training recipe's shape: the unchanged control for that recipe.

Audit's builder (experiments/zero_adapter.py) makes zero adapters in recipe v2's shape
(rank 8, q_proj and v_proj). A recipe v3 candidate (#241) has rank 16 on all seven
projections, so its unchanged control needs that shape too. This module builds one for
either recipe, the same way: every B matrix is zero, so LoRA adds B @ A = 0 to each weight
and the served candidate should compute what the base does, while still going through
vLLM's LoRA path at the recipe's rank.

    uv run python -m tunecheck.training.zero_adapter --recipe qlora_checked_v3 --seed 21 \\
        --out adapters/u21 --model-config /path/to/Qwen3-8B/config.json \\
        --base-revision <40 hex>

It reads layer sizes from the base model's config.json, so no weights are needed. Each A
matrix is filled from the seed with PEFT's default start, so different seeds give different
bytes and hashes. A build record with the seed and the adapter_revision a served run will
record is written next to the folder, never inside it.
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

from tunecheck.training.checked_qlora import RECIPES
from tunecheck.training.provenance import BASE_REVISION, adapter_digest
from tunecheck.training.smoke_qlora import BASE_MODEL

logger = logging.getLogger(__name__)

TRAINING_ZERO_ADAPTER_VERSION = "training-zero-adapter-1"
_ATTENTION = {"q_proj", "k_proj", "v_proj", "o_proj"}
_KEY = "base_model.model.model.layers.{layer}.{block}.{module}.lora_{part}.weight"
_HUB_COMMIT = re.compile(r"[0-9a-f]{40}")


def _module_shapes(
    model_config: dict[str, Any],
) -> dict[str, tuple[int, int]]:
    """(in_features, out_features) of every projection, from a Qwen3 config."""
    hidden = model_config["hidden_size"]
    heads = model_config["num_attention_heads"]
    head_dim = model_config.get("head_dim") or hidden // heads
    kv = (model_config.get("num_key_value_heads") or heads) * head_dim
    inter = model_config["intermediate_size"]
    return {
        "q_proj": (hidden, heads * head_dim),
        "k_proj": (hidden, kv),
        "v_proj": (hidden, kv),
        "o_proj": (heads * head_dim, hidden),
        "gate_proj": (hidden, inter),
        "up_proj": (hidden, inter),
        "down_proj": (inter, hidden),
    }


def _all_b_zero(
    weights: Path,
) -> bool:
    """Read the written file back: True if it has B matrices and every one is zero."""
    lora_b = [t for name, t in load_file(str(weights)).items() if "lora_B" in name]
    return bool(lora_b) and all(not t.any() for t in lora_b)


def zero_adapter_tensors(
    model_config: dict[str, Any],
    seed: int,
    recipe_name: str,
) -> dict[str, torch.Tensor]:
    """Every LoRA tensor of one zero adapter in the recipe's shape.

    Args:
        model_config: The base model's config.json, as a dict.
        seed: Seeds the A matrices. B matrices are zero whatever the seed.
        recipe_name: A key of checked_qlora.RECIPES, e.g. "qlora_checked_v3".

    Returns:
        PEFT-named tensors: a random A (r x in) and a zero B (out x r) per targeted module.

    Raises:
        KeyError: If the recipe is unknown or the config lacks a size this needs.
    """
    recipe = RECIPES[recipe_name]
    generator = torch.Generator().manual_seed(seed)
    shapes = _module_shapes(model_config)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(model_config["num_hidden_layers"]):
        for module in sorted(recipe.target_modules):
            block = "self_attn" if module in _ATTENTION else "mlp"
            in_features, out_features = shapes[module]
            # PEFT's default A start: kaiming_uniform_ with a = sqrt(5), bound 1/sqrt(in).
            bound = 1 / math.sqrt(in_features)
            a = (torch.rand(recipe.lora_r, in_features, generator=generator) * 2 - 1) * bound
            key = _KEY.format(layer=layer, block=block, module=module, part="{}")
            tensors[key.format("A")] = a.contiguous()
            tensors[key.format("B")] = torch.zeros(out_features, recipe.lora_r)
    return tensors


def adapter_config(
    recipe_name: str,
    base_model: str,
    base_revision: str,
) -> LoraConfig:
    """The recipe's LoRA config, built by PEFT so it has a trained adapter's fields."""
    recipe = RECIPES[recipe_name]
    config = LoraConfig(
        base_model_name_or_path=base_model,
        revision=base_revision,
        r=recipe.lora_r,
        lora_alpha=recipe.lora_alpha,
        lora_dropout=recipe.lora_dropout,
        bias=recipe.bias,
        target_modules=list(recipe.target_modules),
        task_type=recipe.task_type,
        inference_mode=True,
    )
    # A set's saved order can change between processes, which would change the hash.
    config.target_modules = sorted(recipe.target_modules)
    return config


def build_zero_adapter(
    out_dir: Path,
    model_config: dict[str, Any],
    seed: int,
    recipe_name: str,
    base_revision: str = BASE_REVISION,
    base_model: str = BASE_MODEL,
) -> dict[str, Any]:
    """Write a zero adapter to out_dir and its build record beside it.

    Args:
        out_dir: A folder that does not exist yet, or an empty one.
        model_config: The base model's config.json, as a dict.
        seed: Seeds the A matrices; use a different seed for each rerun.
        recipe_name: A key of checked_qlora.RECIPES.
        base_revision: The base model's 40-hex Hub commit.
        base_model: The base model's Hub id.

    Returns:
        The build record, also saved as <out_dir>.build.json.

    Raises:
        ValueError: If base_revision is not a 40-hex commit.
        KeyError: If the recipe is unknown.
        FileExistsError: If out_dir holds files, or the build record exists.
    """
    if not _HUB_COMMIT.fullmatch(base_revision):
        raise ValueError(f"base_revision must be a 40-hex Hub commit, got {base_revision!r}")
    if recipe_name not in RECIPES:
        raise KeyError(f"unknown recipe {recipe_name!r}; choose from {sorted(RECIPES)}")
    record_path = out_dir.with_name(out_dir.name + ".build.json")
    taken = out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))
    if taken or record_path.exists():
        raise FileExistsError(f"{out_dir} or {record_path} already exists; pick a new folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = zero_adapter_tensors(model_config, seed, recipe_name)
    weights = out_dir / "adapter_model.safetensors"
    save_file(tensors, str(weights))
    adapter_config(recipe_name, base_model, base_revision).save_pretrained(str(out_dir))
    record = {
        "record": "zero adapter build (unchanged control)",
        "version": TRAINING_ZERO_ADAPTER_VERSION,
        "recipe": recipe_name,
        "seed": seed,
        "base_model": base_model,
        "base_revision": base_revision,
        "lora_b_all_zero": _all_b_zero(weights),
        "tensors": len(tensors),
        "adapter_revision": f"sha256:{adapter_digest(out_dir)}",
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    logger.info("wrote zero adapter %s (%s, seed %d)", out_dir, recipe_name, seed)
    return record


def main() -> None:
    """Build one zero adapter from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=sorted(RECIPES), required=True)
    parser.add_argument("--seed", type=int, required=True, help="Seeds the A matrices")
    parser.add_argument("--out", type=Path, required=True, help="New folder for the adapter")
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--base-revision", default=BASE_REVISION)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    model_config = json.loads(args.model_config.read_text(encoding="utf-8"))
    build_zero_adapter(args.out, model_config, args.seed, args.recipe, args.base_revision)


if __name__ == "__main__":
    main()
