"""CPU checks for export identity and assistant-only loss masking."""

import json
import sys
from types import SimpleNamespace

import pytest

from tunecheck.training.smoke_qlora import _example, train


class Tokenizer:
    def __init__(self, prefix, full):
        self.prefix, self.full = prefix, full

    def apply_chat_template(self, messages, **kwargs):
        return self.prefix if kwargs["add_generation_prompt"] else self.full


def test_masks_only_prompt_tokens(monkeypatch):
    fake = SimpleNamespace(
        tensor=lambda value, **kw: value, ones=lambda shape, **kw: shape, long="long"
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    example = _example(Tokenizer([1, 2], [1, 2, 3, 4]), "request", "answer")
    assert example["labels"] == [[-100, -100, 3, 4]]


@pytest.mark.parametrize("prefix,full", [([1, 2], [1, 9, 3]), ([1, 2], [1, 2]), ([1], [1] * 2049)])
def test_invalid_training_sequences_rejected(prefix, full):
    with pytest.raises(ValueError):
        _example(Tokenizer(prefix, full), "request", "answer")


def test_existing_output_is_never_overwritten(tmp_path):
    marker = tmp_path / "adapter_model.safetensors"
    marker.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        train(tmp_path)
    assert marker.read_bytes() == b"original"


@pytest.fixture
def cpu_runtime(monkeypatch):
    """Exercise the train entry point while recording the actual library calls."""
    calls = {"backward": 0, "steps": 0, "batches": []}
    trainable = SimpleNamespace(requires_grad=True)
    frozen = SimpleNamespace(requires_grad=False)

    class Loss:
        def backward(self):
            calls["backward"] += 1

        def detach(self):
            return self

        def cpu(self):
            return 0.5

    class Model:
        def train(self):
            pass

        def parameters(self):
            return [trainable, frozen]

        def __call__(self, **kwargs):
            calls["batches"].append(kwargs)
            return SimpleNamespace(loss=Loss())

        def save_pretrained(self, path):
            (path / "adapter_model.safetensors").write_bytes(b"weights")
            (path / "adapter_config.json").write_text(json.dumps(calls["lora"]))

    def record(name, value):
        calls[name] = value
        return value

    def optimizer(parameters, **kwargs):
        calls["optimizer"] = {"parameters": list(parameters), **kwargs}
        return SimpleNamespace(zero_grad=noop, step=lambda: increment("steps"))

    def increment(name):
        calls[name] += 1

    def load_model(*args, **kwargs):
        calls["model_load"] = (args, kwargs)
        if calls.get("load_failure"):
            raise RuntimeError("simulated model download failure")
        return Model()

    def noop(*args, **kwargs):
        return None

    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        manual_seed_all=lambda seed: record("cuda_seed", seed),
        synchronize=noop,
        reset_peak_memory_stats=noop,
        max_memory_allocated=lambda: 2**20,
    )
    fake_torch = SimpleNamespace(
        cuda=cuda,
        manual_seed=lambda seed: record("seed", seed),
        bfloat16="bf16",
        tensor=lambda value, **kw: value,
        ones=lambda shape, **kw: shape,
        long="long",
        isfinite=lambda loss: not calls.get("nonfinite_loss"),
        optim=SimpleNamespace(AdamW=optimizer),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            LoraConfig=lambda **kw: record("lora", kw),
            prepare_model_for_kbit_training=lambda model, **kw: model,
            get_peft_model=lambda model, config: record("applied_lora", config) and model,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *a, **k: Tokenizer([1, 2], [1, 2, 3, 4])
            ),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
            BitsAndBytesConfig=lambda **kw: record("quantization", kw),
        ),
    )
    times = iter(range(30))
    monkeypatch.setattr("tunecheck.training.smoke_qlora.time.perf_counter", lambda: next(times))
    calls["trainable"] = trainable
    return calls


def test_train_uses_fixed_recipe_in_actual_configs_and_metadata(tmp_path, cpu_runtime):
    from tunecheck.training.smoke_qlora import BASE_MODEL, BASE_REVISION

    result = train(tmp_path / "adapter")
    assert cpu_runtime["seed"] == cpu_runtime["cuda_seed"] == result["seed"] == 42
    assert cpu_runtime["quantization"] == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "bf16",
        "bnb_4bit_use_double_quant": True,
    }
    args, kwargs = cpu_runtime["model_load"]
    assert args == (BASE_MODEL,)
    assert kwargs == {
        "revision": BASE_REVISION,
        "quantization_config": cpu_runtime["quantization"],
        "dtype": "bf16",
        "device_map": {"": 0},
    }
    assert (
        cpu_runtime["applied_lora"]
        == cpu_runtime["lora"]
        == {
            "revision": BASE_REVISION,
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": ["q_proj", "v_proj"],
            "task_type": "CAUSAL_LM",
        }
    )
    assert cpu_runtime["optimizer"] == {
        "parameters": [cpu_runtime["trainable"]],
        "lr": 2e-4,
    }
    assert cpu_runtime["steps"] == cpu_runtime["backward"] == result["steps"] == 4
    assert all(batch["labels"] == [[-100, -100, 3, 4]] for batch in cpu_runtime["batches"])
    assert result["recipe"] == {
        "seed": 42,
        "load_in_4bit": True,
        "quant_type": "nf4",
        "use_double_quant": True,
        "quantization": "nf4+double-quant",
        "compute_dtype": "bf16",
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": ["q_proj", "v_proj"],
        "task_type": "CAUSAL_LM",
        "learning_rate": 2e-4,
        "batch_size": 1,
        "max_tokens": 2048,
    }


def test_export_metadata_has_separate_timers_and_both_file_hashes(tmp_path, cpu_runtime):
    from tunecheck.training.provenance import adapter_digest

    output = tmp_path / "new-adapter"
    result = train(output)
    assert result["model_load_s"] == result["training_s"] == result["export_s"] == 1
    assert result["training_quantization"] == "nf4+double-quant"
    assert result["intended_serving_precision"] == "bf16"
    assert result["serving_precision_verified"] is False
    assert result["adapter_merged"] is False
    assert result["adapter_revision"] == f"sha256:{adapter_digest(output)}"
    assert set(result["adapter_files_sha256"]) == {
        "adapter_model.safetensors",
        "adapter_config.json",
    }
    assert not (output / "tokenizer_config.json").exists()


@pytest.mark.parametrize("failure", ["load_failure", "nonfinite_loss"])
def test_failure_before_export_allows_same_output_path_to_retry(tmp_path, cpu_runtime, failure):
    output = tmp_path / "adapter"
    cpu_runtime[failure] = True
    with pytest.raises(RuntimeError):
        train(output)
    assert not output.exists()
    cpu_runtime[failure] = False
    assert train(output)["steps"] == 4
