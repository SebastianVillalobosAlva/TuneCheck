"""Build a zero adapter: the unchanged control for eval 2.

The regression-candidates plan (experiments/regression-candidates-plan.md, "Unchanged
control") makes the unchanged control a LoRA adapter whose B matrices are all zero. LoRA
adds B @ A to each weight it targets, so with B = 0 the adapter adds nothing and the
candidate should compute what the base does. It still goes through vLLM's LoRA path, like a
real candidate, so any lost case comes from serving and rerunning, not from training.

    uv run python -m experiments.zero_adapter --seed 1 --out adapters/zero-seed1 \\
        --model-config /path/to/Qwen3-8B/config.json --base-revision <40 hex>

What it does:
- Reads the layer sizes from the base model's config.json, so no model weights are needed.
- Writes the two files vLLM and Training's checks accept (adapter_config.json and
  adapter_model.safetensors), using Training's recipe: r=8, alpha=16, q_proj and v_proj.
- Fills each A matrix from the seed (PEFT's default kaiming-uniform start), so adapters
  built with different seeds have different bytes and hashes (plan: "each rerun uses a
  separately built zero adapter, each with its own seed"). Every B matrix is zero.
- Writes a build record next to the folder, never inside it, so the adapter folder holds
  only adapter files and says nothing about being a control.

What it does not do: check that vLLM serves it the same as the base. That is step A2 of the
plan, on the GPU (see experiments/eval2-pilot.md). Training's merge_adapter refuses a zero
adapter on purpose ("adapter changes no weight"), so it is never merged for the probe.
"""

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

logger = logging.getLogger(__name__)

ZERO_ADAPTER_VERSION: int = 1
BASE_MODEL: str = "Qwen/Qwen3-8B"
LORA_R: int = 8
LORA_ALPHA: int = 16
TARGET_MODULES: tuple[str, str] = ("q_proj", "v_proj")
_KEY = "base_model.model.model.layers.{layer}.self_attn.{module}.lora_{part}.weight"


def _module_shapes(
    model_config: dict[str, Any],
) -> dict[str, tuple[int, int]]:
    """Return (in_features, out_features) for q_proj and v_proj, from a Qwen3 config."""
    hidden = model_config["hidden_size"]
    heads = model_config["num_attention_heads"]
    head_dim = model_config.get("head_dim") or hidden // heads
    kv_heads = model_config.get("num_key_value_heads") or heads
    return {"q_proj": (hidden, heads * head_dim), "v_proj": (hidden, kv_heads * head_dim)}


def _sha256(
    path: Path,
) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    base_revision: str | None,
) -> dict[str, Any]:
    """The adapter_config.json for a zero adapter, in PEFT's LoRA format."""
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "revision": base_revision,
        "r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": list(TARGET_MODULES),
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "modules_to_save": None,
        "use_rslora": False,
        "use_dora": False,
    }


def build_zero_adapter(
    out_dir: Path,
    model_config: dict[str, Any],
    seed: int,
    base_model: str = BASE_MODEL,
    base_revision: str | None = None,
) -> dict[str, Any]:
    """Write a zero adapter to out_dir and its build record beside it.

    Args:
        out_dir: A folder that does not exist yet, or an empty one.
        model_config: The base model's config.json, as a dict.
        seed: Seeds the A matrices; use a different seed for each rerun.
        base_model: The base model's Hub id, written into adapter_config.json.
        base_revision: The base model's 40-hex Hub commit, or None.

    Returns:
        The build record, also saved as <out_dir>.build.json.

    Raises:
        FileExistsError: If out_dir is a file or holds files, or the build record exists.
    """
    record_path = out_dir.with_name(out_dir.name + ".build.json")
    taken = out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))
    if taken or record_path.exists():
        raise FileExistsError(f"{out_dir} or {record_path} already exists; pick a new folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = zero_adapter_tensors(model_config, seed)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    config = adapter_config(base_model, base_revision)
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    record = {
        "record": "zero adapter build (eval 2 unchanged control)",
        "zero_adapter_version": ZERO_ADAPTER_VERSION,
        "seed": seed,
        "base_model": base_model,
        "base_revision": base_revision,
        "lora_b_all_zero": all(not t.any() for k, t in tensors.items() if "lora_B" in k),
        "tensors": len(tensors),
        "files_sha256": {
            name: _sha256(out_dir / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        },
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
    parser.add_argument("--base-revision", default=None, help="Base model's 40-hex commit")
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
    build_zero_adapter(args.out, model_config, args.seed, args.base_model, args.base_revision)


if __name__ == "__main__":
    main()
