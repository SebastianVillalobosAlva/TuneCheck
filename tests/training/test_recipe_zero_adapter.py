"""CPU checks for Training's zero adapter in a recipe's shape (tunecheck.training.zero_adapter)."""

import json
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from tunecheck.training.checked_qlora import RECIPES, TRAINING_RECIPE, TRAINING_RECIPE_V3
from tunecheck.training.provenance import adapter_digest
from tunecheck.training.zero_adapter import build_zero_adapter

_TINY = {
    "vocab_size": 128,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
}
_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
_TOKENS = torch.tensor([[1, 5, 9, 17, 33]])


def _tiny_base(
    tmp_path: Path,
) -> Path:
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(**_TINY)).save_pretrained(tmp_path / "base")
    return tmp_path / "base"


@pytest.mark.parametrize("recipe", [TRAINING_RECIPE, TRAINING_RECIPE_V3])
def test_zero_adapter_matches_base_logits_and_every_a_is_loaded(tmp_path, recipe):
    base_dir = _tiny_base(tmp_path)
    record = build_zero_adapter(tmp_path / "zero", _TINY, 1, recipe, _REVISION, str(base_dir))
    assert record["lora_b_all_zero"] is True
    base = Qwen3ForCausalLM.from_pretrained(base_dir).eval()
    with torch.no_grad():
        expected = base(_TOKENS).logits
        wrapped = PeftModel.from_pretrained(base, tmp_path / "zero").eval()
        got = wrapped(_TOKENS).logits
    assert torch.equal(got, expected)
    # PEFT loads with strict=False and zeroes B itself, so equal logits would also pass with
    # misnamed keys. Every A in the file must be what the model holds.
    saved = load_file(str(tmp_path / "zero" / "adapter_model.safetensors"))
    loaded = {
        name.replace(".default", ""): param
        for name, param in wrapped.state_dict().items()
        if "lora_A" in name
    }
    file_a = {name: t for name, t in saved.items() if "lora_A" in name}
    modules = len(RECIPES[recipe].target_modules)
    assert len(file_a) == modules * _TINY["num_hidden_layers"] == len(loaded)
    for name, tensor in file_a.items():
        assert torch.equal(loaded[name], tensor), name


def test_nonzero_b_changes_logits(tmp_path):
    base_dir = _tiny_base(tmp_path)
    build_zero_adapter(tmp_path / "zero", _TINY, 1, TRAINING_RECIPE_V3, _REVISION, str(base_dir))
    weights = tmp_path / "zero" / "adapter_model.safetensors"
    tensors = load_file(str(weights))
    tensors[next(k for k in tensors if "mlp.down_proj.lora_B" in k)][0, 0] = 1.0
    save_file(tensors, str(weights))
    base = Qwen3ForCausalLM.from_pretrained(base_dir).eval()
    with torch.no_grad():
        expected = base(_TOKENS).logits
        changed = PeftModel.from_pretrained(base, tmp_path / "zero").eval()(_TOKENS).logits
    assert not torch.equal(changed, expected)


def test_v3_files_match_what_peft_saves_for_a_v3_adapter(tmp_path):
    recipe = RECIPES[TRAINING_RECIPE_V3]
    model = get_peft_model(
        Qwen3ForCausalLM(Qwen3Config(**_TINY)),
        LoraConfig(
            revision=_REVISION,
            r=recipe.lora_r,
            lora_alpha=recipe.lora_alpha,
            lora_dropout=recipe.lora_dropout,
            bias="none",
            target_modules=list(recipe.target_modules),
            task_type="CAUSAL_LM",
        ),
    )
    model.save_pretrained(tmp_path / "peft")
    build_zero_adapter(tmp_path / "zero", _TINY, 1, TRAINING_RECIPE_V3, _REVISION)
    ref = load_file(str(tmp_path / "peft" / "adapter_model.safetensors"))
    ours = load_file(str(tmp_path / "zero" / "adapter_model.safetensors"))
    assert {k: (v.shape, v.dtype) for k, v in ours.items()} == {
        k: (v.shape, v.dtype) for k, v in ref.items()
    }
    ref_config = json.loads((tmp_path / "peft" / "adapter_config.json").read_text())
    our_config = json.loads((tmp_path / "zero" / "adapter_config.json").read_text())
    assert set(our_config) == set(ref_config)
    for field in ("r", "lora_alpha", "lora_dropout", "bias", "revision", "task_type"):
        assert our_config[field] == ref_config[field], field
    assert our_config["target_modules"] == sorted(recipe.target_modules)


def test_seeds_change_the_hash_and_rebuilds_match(tmp_path):
    a = build_zero_adapter(tmp_path / "a", _TINY, 21, TRAINING_RECIPE_V3, _REVISION)
    b = build_zero_adapter(tmp_path / "b", _TINY, 22, TRAINING_RECIPE_V3, _REVISION)
    again = build_zero_adapter(tmp_path / "c", _TINY, 21, TRAINING_RECIPE_V3, _REVISION)
    assert a["adapter_revision"] != b["adapter_revision"]
    assert a["adapter_revision"] == again["adapter_revision"]
    assert a["adapter_revision"] == f"sha256:{adapter_digest(tmp_path / 'a')}"


def test_refuses_bad_input_before_writing(tmp_path):
    with pytest.raises(ValueError):
        build_zero_adapter(tmp_path / "z", _TINY, 1, TRAINING_RECIPE_V3, "main")
    with pytest.raises(KeyError):
        build_zero_adapter(tmp_path / "z", _TINY, 1, "qlora_checked_v9", _REVISION)
    assert not (tmp_path / "z").exists()
    build_zero_adapter(tmp_path / "z", _TINY, 1, TRAINING_RECIPE_V3, _REVISION)
    with pytest.raises(FileExistsError):
        build_zero_adapter(tmp_path / "z", _TINY, 2, TRAINING_RECIPE_V3, _REVISION)
