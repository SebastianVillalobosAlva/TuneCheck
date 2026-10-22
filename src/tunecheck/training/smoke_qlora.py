"""Run a small, fixed QLoRA pipeline check on the GPU worker.

The embedded synthetic examples test training and adapter export only. They are
not a TuneCheck training dataset or evidence of improved task performance.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "Qwen/Qwen3-8B"
BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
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


def _example(tokenizer: AutoTokenizer, prompt: str, answer: str) -> dict[str, torch.Tensor]:
    messages = [
        {"role": "system", "content": "Give a short, helpful customer-support reply."},
        {"role": "user", "content": prompt},
    ]
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )["input_ids"]
    full = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": answer}],
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )["input_ids"]
    if full[: len(prefix)] != prefix:
        raise ValueError("Qwen chat template changed; cannot mask the prompt safely")
    if len(full) > 512:
        raise ValueError("smoke example exceeds the fixed 512-token limit")
    return {
        "input_ids": torch.tensor([full], device="cuda"),
        "attention_mask": torch.ones((1, len(full)), dtype=torch.long, device="cuda"),
        "labels": torch.tensor([[-100] * len(prefix) + full[len(prefix) :]], device="cuda"),
    }


def train(output_dir: Path) -> dict[str, object]:
    """Train four steps, save a PEFT adapter, and return measured metadata."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("this recipe requires an NVIDIA GPU with BF16 support")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    batches = [_example(tokenizer, prompt, answer) for prompt, answer in EXAMPLES]
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    start = time.perf_counter()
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
    torch.cuda.reset_peak_memory_stats()
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError("QLoRA loss became non-finite")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    adapter_file = output_dir / "adapter_model.safetensors"
    result: dict[str, object] = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "seed": SEED,
        "steps": len(batches),
        "losses": losses,
        "elapsed_s": time.perf_counter() - start,
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "adapter_sha256": hashlib.sha256(adapter_file.read_bytes()).hexdigest(),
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
    print(json.dumps(train(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
