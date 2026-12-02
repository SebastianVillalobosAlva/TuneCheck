"""Tests for the eval 2 unchanged control's zero adapter (experiments/zero_adapter.py)."""

import json
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from experiments.zero_adapter import build_zero_adapter, zero_adapter_tensors
from tunecheck.training.provenance import adapter_digest, check_adapter_folder

_TINY = {
    "vocab_size": 128,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
}
_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def _tiny_base(
    tmp_path: Path,
) -> Path:
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**_TINY))
    model.save_pretrained(tmp_path / "base")
    return tmp_path / "base"


def test_zero_adapter_matches_base_logits(tmp_path: Path) -> None:
    base_dir = _tiny_base(tmp_path)
    build_zero_adapter(tmp_path / "zero", _TINY, seed=1, base_model=str(base_dir))
    base = Qwen3ForCausalLM.from_pretrained(base_dir).eval()
    tokens = torch.tensor([[1, 5, 9, 17, 33]])
    with torch.no_grad():
        expected = base(tokens).logits
        wrapped = PeftModel.from_pretrained(base, tmp_path / "zero").eval()
        # Every targeted layer was replaced: the adapter is really on the LoRA path.
        lora_layers = [n for n, m in wrapped.named_modules() if hasattr(m, "lora_A")]
        assert len(lora_layers) == 2 * _TINY["num_hidden_layers"]
        assert torch.equal(wrapped(tokens).logits, expected)


def test_nonzero_b_changes_logits(tmp_path: Path) -> None:
    """The other side: the same files with one B entry set do change the output."""
    base_dir = _tiny_base(tmp_path)
    build_zero_adapter(tmp_path / "zero", _TINY, seed=1, base_model=str(base_dir))
    weights = tmp_path / "zero" / "adapter_model.safetensors"
    tensors = load_file(str(weights))
    key = next(k for k in tensors if "lora_B" in k)
    tensors[key][0, 0] = 1.0
    save_file(tensors, str(weights))
    base = Qwen3ForCausalLM.from_pretrained(base_dir).eval()
    tokens = torch.tensor([[1, 5, 9, 17, 33]])
    with torch.no_grad():
        expected = base(tokens).logits
        changed = PeftModel.from_pretrained(base, tmp_path / "zero").eval()(tokens).logits
    assert not torch.equal(changed, expected)


def test_every_b_is_zero_and_shapes_follow_the_config() -> None:
    tensors = zero_adapter_tensors(_TINY, seed=3)
    assert len(tensors) == 2 * 2 * _TINY["num_hidden_layers"]
    for name, tensor in tensors.items():
        if "lora_B" in name:
            assert not tensor.any()
        else:
            assert tensor.any()
    q = "base_model.model.model.layers.0.self_attn.q_proj"
    v = "base_model.model.model.layers.0.self_attn.v_proj"
    assert tensors[f"{q}.lora_A.weight"].shape == (8, 32)
    assert tensors[f"{q}.lora_B.weight"].shape == (32, 8)
    assert tensors[f"{v}.lora_B.weight"].shape == (16, 8)


def test_seeds_give_different_bytes_and_same_seed_repeats(tmp_path: Path) -> None:
    one = build_zero_adapter(tmp_path / "a", _TINY, seed=1)
    again = build_zero_adapter(tmp_path / "b", _TINY, seed=1)
    other = build_zero_adapter(tmp_path / "c", _TINY, seed=2)
    weights = "adapter_model.safetensors"
    assert one["files_sha256"][weights] == again["files_sha256"][weights]
    assert one["files_sha256"][weights] != other["files_sha256"][weights]


def test_training_folder_check_accepts_it(tmp_path: Path) -> None:
    build_zero_adapter(tmp_path / "zero", _TINY, seed=1, base_revision=_REVISION)
    folder = tmp_path / "zero"
    result = check_adapter_folder(
        folder,
        model_id="Qwen/Qwen3-8B",
        adapter_revision=f"sha256:{adapter_digest(folder)}",
        base_revision=_REVISION,
    )
    assert result["verified"], result["errors"]


def test_build_record_stays_outside_the_folder(tmp_path: Path) -> None:
    record = build_zero_adapter(tmp_path / "zero", _TINY, seed=1, base_revision=_REVISION)
    assert sorted(p.name for p in (tmp_path / "zero").iterdir()) == [
        "adapter_config.json",
        "adapter_model.safetensors",
    ]
    saved = json.loads((tmp_path / "zero.build.json").read_text())
    assert saved == record
    assert saved["lora_b_all_zero"] is True
    assert saved["seed"] == 1


def test_refuses_a_folder_that_holds_files(tmp_path: Path) -> None:
    build_zero_adapter(tmp_path / "zero", _TINY, seed=1)
    with pytest.raises(FileExistsError):
        build_zero_adapter(tmp_path / "zero", _TINY, seed=2)


def test_refuses_an_out_path_that_is_a_file(tmp_path: Path) -> None:
    (tmp_path / "zero").write_text("not a folder")
    with pytest.raises(FileExistsError):
        build_zero_adapter(tmp_path / "zero", _TINY, seed=1)


def test_refuses_when_the_build_record_exists(tmp_path: Path) -> None:
    (tmp_path / "zero.build.json").write_text("{}")
    with pytest.raises(FileExistsError):
        build_zero_adapter(tmp_path / "zero", _TINY, seed=1)


def test_refuses_a_config_missing_sizes(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        build_zero_adapter(tmp_path / "zero", {"hidden_size": 32}, seed=1)
