"""Run a small, fixed QLoRA pipeline check on the GPU worker.

The embedded synthetic examples test training and adapter export only. They are
not a TuneCheck training dataset or evidence of improved task performance.
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from tunecheck.training.provenance import BASE_REVISION, _file_hashes, adapter_digest

logger = logging.getLogger(__name__)

BASE_MODEL = "Qwen/Qwen3-8B"
SEED = 42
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
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    full = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": answer}],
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
        raise ValueError("smoke example has no assistant target tokens")
    if full[: len(prefix)] != prefix:
        raise ValueError("Qwen chat template changed; cannot mask the prompt safely")
    if len(full) > 512:
        raise ValueError("smoke example exceeds the fixed 512-token limit")
    import torch

    return {
        "input_ids": torch.tensor([full], device="cuda"),
        "attention_mask": torch.ones((1, len(full)), dtype=torch.long, device="cuda"),
        "labels": torch.tensor([[-100] * len(prefix) + full[len(prefix) :]], device="cuda"),
    }


def train(output_dir: Path) -> dict[str, object]:
    """Train four steps, save a PEFT adapter, and return measured metadata."""
    if output_dir.exists():
        raise FileExistsError(f"smoke output already exists: {output_dir}")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("this recipe requires an NVIDIA GPU with BF16 support")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    output_dir.mkdir(parents=True, exist_ok=False)
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    batches = [_example(tokenizer, prompt, answer) for prompt, answer in EXAMPLES]
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            revision=BASE_REVISION,
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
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
    model.save_pretrained(output_dir)
    export_s = time.perf_counter() - export_start
    result: dict[str, object] = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "seed": SEED,
        "steps": len(batches),
        "losses": losses,
        "model_load_s": model_load_s,
        "training_s": training_s,
        "export_s": export_s,
        "training_quantization": "nf4+double-quant",
        "training_compute_dtype": "bf16",
        "intended_serving_precision": "bf16",
        "serving_precision_verified": False,
        "adapter_merged": False,
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "adapter_files_sha256": _file_hashes(output_dir),
        "adapter_revision": f"sha256:{adapter_digest(output_dir)}",
        "recipe": {
            "quantization": "nf4+double-quant",
            "compute_dtype": "bf16",
            "lora_r": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "v_proj"],
            "learning_rate": 2e-4,
            "batch_size": 1,
            "max_tokens": 512,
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
