"""CPU checks for export identity and assistant-only loss masking."""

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


@pytest.mark.parametrize("prefix,full", [([1, 2], [1, 9, 3]), ([1, 2], [1, 2]), ([1], [1] * 513)])
def test_invalid_training_sequences_rejected(prefix, full):
    with pytest.raises(ValueError):
        _example(Tokenizer(prefix, full), "request", "answer")


def test_existing_output_is_never_overwritten(tmp_path):
    marker = tmp_path / "adapter_model.safetensors"
    marker.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        train(tmp_path)
    assert marker.read_bytes() == b"original"


def test_export_metadata_has_separate_timers_and_both_file_hashes(tmp_path, monkeypatch):
    import json

    from tunecheck.training.provenance import adapter_digest
    from tunecheck.training.smoke_qlora import BASE_REVISION

    class Loss:
        def backward(self):
            pass

        def detach(self):
            return self

        def cpu(self):
            return 0.5

    class Model:
        def train(self):
            pass

        def parameters(self):
            return [SimpleNamespace(requires_grad=True)]

        def __call__(self, **kwargs):
            return SimpleNamespace(loss=Loss())

        def save_pretrained(self, path):
            (path / "adapter_model.safetensors").write_bytes(b"weights")
            (path / "adapter_config.json").write_text(json.dumps({"revision": BASE_REVISION}))

    def noop(*args, **kwargs):
        return None

    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        manual_seed_all=noop,
        synchronize=noop,
        reset_peak_memory_stats=noop,
        max_memory_allocated=lambda: 2**20,
    )
    fake_torch = SimpleNamespace(
        cuda=cuda,
        manual_seed=noop,
        bfloat16="bf16",
        isfinite=lambda loss: True,
        optim=SimpleNamespace(AdamW=lambda *a, **k: SimpleNamespace(zero_grad=noop, step=noop)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            LoraConfig=lambda **kw: kw,
            prepare_model_for_kbit_training=lambda model, **kw: model,
            get_peft_model=lambda model, config: model,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: object()),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: Model()),
            BitsAndBytesConfig=lambda **kw: kw,
        ),
    )
    monkeypatch.setattr("tunecheck.training.smoke_qlora._example", lambda *a: {})
    times = iter(range(6))
    monkeypatch.setattr("tunecheck.training.smoke_qlora.time.perf_counter", lambda: next(times))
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
