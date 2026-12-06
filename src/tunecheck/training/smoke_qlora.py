"""Run a small, fixed QLoRA pipeline check on the GPU worker.

The embedded synthetic examples test training and adapter export only. They are
not a TuneCheck training dataset or evidence of improved task performance.
"""

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tunecheck.training.provenance import BASE_REVISION, _file_hashes, adapter_digest

logger = logging.getLogger(__name__)

BASE_MODEL = "Qwen/Qwen3-8B"


@dataclass(frozen=True)
class _Recipe:
    seed: int = 42
    load_in_4bit: bool = True
    quant_type: str = "nf4"
    use_double_quant: bool = True
    compute_dtype: str = "bf16"
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    bias: str = "none"
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    task_type: str = "CAUSAL_LM"
    learning_rate: float = 2e-4
    batch_size: int = 1
    # Workflow 1 conversations with their tool schemas run about 730 to 880 tokens.
    max_tokens: int = 2048

    @property
    def quantization(self) -> str:
        suffix = "+double-quant" if self.use_double_quant else ""
        return self.quant_type + suffix


RECIPE = _Recipe()
# qlora_checked_v3 (#241): LoRA on every attention and MLP projection, rank 16.
# Everything else matches RECIPE. Only checked_qlora uses it (with two passes over
# the data, set there); the smoke job and Audit's zero adapters stay on RECIPE.
RECIPE_V3 = _Recipe(
    lora_r=16,
    lora_alpha=32,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
)
EXAMPLES = (
    (
        "Tell a customer that a package is delayed by one day.",
        "Your package is delayed by one day. I'm sorry for the inconvenience.",
    ),
    (
        "Confirm that a support request was received.",
        "We received your support request and will follow up soon.",
    ),
    (
        "Explain that an account email can be changed after identity verification.",
        "We can change your account email after verifying your identity.",
    ),
    (
        "Ask a customer for an order number to look up their shipment.",
        "Could you share your order number so I can look up the shipment?",
    ),
)


def _example(
    tokenizer: Any,
    prompt: str,
    answer: str,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": "Give a short, helpful customer-support reply."},
        {"role": "user", "content": prompt},
    ]
    return _batch(tokenizer, [*messages, {"role": "assistant", "content": answer}])


def _token_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[int], int]:
    """Tokenize a conversation whose last message is the assistant reply to learn.

    Args:
        tokenizer: The base model's tokenizer.
        messages: The conversation up to and including the target reply.
        tools: Tool schemas in the OpenAI function format, rendered into the
            system prompt exactly as vLLM renders them at audit time.

    Returns:
        The full token ids and the number of leading prompt tokens to mask.
    """
    prefix = tokenizer.apply_chat_template(
        messages[:-1],
        tools=tools,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    # Tokenizer versions may return token IDs or a mapping containing them.
    if not isinstance(prefix, list):
        prefix = prefix["input_ids"]
    if not isinstance(full, list):
        full = full["input_ids"]
    if len(full) <= len(prefix):
        raise ValueError("training example has no assistant target tokens")
    if full[: len(prefix)] != prefix:
        raise ValueError("Qwen chat template changed; cannot mask the prompt safely")
    if len(full) > RECIPE.max_tokens:
        raise ValueError(
            f"training example has {len(full)} tokens, over the fixed "
            f"{RECIPE.max_tokens}-token limit"
        )
    return full, len(prefix)


def _batch(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    full, n_prefix = _token_ids(tokenizer, messages, tools)
    import torch

    return {
        "input_ids": torch.tensor([full] * RECIPE.batch_size, device="cuda"),
        "attention_mask": torch.ones(
            (RECIPE.batch_size, len(full)), dtype=torch.long, device="cuda"
        ),
        "labels": torch.tensor(
            [[-100] * n_prefix + full[n_prefix:]] * RECIPE.batch_size, device="cuda"
        ),
    }


def _model_and_optimizer(
    checkpoint_adapter: Path | None = None,
    recipe: _Recipe = RECIPE,
) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("this recipe requires an NVIDIA GPU with BF16 support")
    torch.manual_seed(recipe.seed)
    torch.cuda.manual_seed_all(recipe.seed)
    compute_dtype = {"bf16": torch.bfloat16}[recipe.compute_dtype]
    quantization = BitsAndBytesConfig(
        load_in_4bit=recipe.load_in_4bit,
        bnb_4bit_quant_type=recipe.quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=recipe.use_double_quant,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        quantization_config=quantization,
        dtype=compute_dtype,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if checkpoint_adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, checkpoint_adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                revision=BASE_REVISION,
                r=recipe.lora_r,
                lora_alpha=recipe.lora_alpha,
                lora_dropout=recipe.lora_dropout,
                bias=recipe.bias,
                target_modules=list(recipe.target_modules),
                task_type=recipe.task_type,
            ),
        )
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=recipe.learning_rate
    )
    return model, optimizer


def train(output_dir: Path) -> dict[str, object]:
    """Train four steps, save a PEFT adapter, and return measured metadata."""
    if output_dir.exists():
        raise FileExistsError(f"smoke output already exists: {output_dir}")
    import torch
    from transformers import AutoTokenizer

    load_start = time.perf_counter()
    model, optimizer = _model_and_optimizer()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    batches = [_example(tokenizer, prompt, answer) for prompt, answer in EXAMPLES]
    losses = []
    torch.cuda.synchronize()
    model_load_s = time.perf_counter() - load_start
    torch.cuda.reset_peak_memory_stats()
    training_start = time.perf_counter()
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError("QLoRA loss became non-finite")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    torch.cuda.synchronize()
    training_s = time.perf_counter() - training_start
    export_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output_dir)
    export_s = time.perf_counter() - export_start
    result: dict[str, object] = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "seed": RECIPE.seed,
        "steps": len(batches),
        "losses": losses,
        "model_load_s": model_load_s,
        "training_s": training_s,
        "export_s": export_s,
        "training_quantization": RECIPE.quantization,
        "training_compute_dtype": RECIPE.compute_dtype,
        "intended_serving_precision": "bf16",
        "serving_precision_verified": False,
        "adapter_merged": False,
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "adapter_files_sha256": _file_hashes(output_dir),
        "adapter_revision": f"sha256:{adapter_digest(output_dir)}",
        "recipe": {
            **asdict(RECIPE),
            "quantization": RECIPE.quantization,
            "target_modules": list(RECIPE.target_modules),
        },
    }
    (output_dir / "smoke-result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    logger.info("%s", json.dumps(train(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
