"""Tests for the eval 2 unchanged control's zero adapter (experiments/zero_adapter.py)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from experiments import zero_adapter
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
# Enough seeds that the set order of q_proj and v_proj differs between at least two.
_HASH_SEEDS = ("0", "1", "2", "3")
# The sizes in Qwen3-8B's config.json at _REVISION.
_QWEN3_8B = {
    "hidden_size": 4096,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
}
_PILOT_RESULTS = Path(__file__).parents[2] / "evals" / "results" / "eval2-pilot-2026-12-03"
_TOKENS = torch.tensor([[1, 5, 9, 17, 33]])


def _tiny_base(
    tmp_path: Path,
) -> Path:
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(**_TINY)).save_pretrained(tmp_path / "base")
    return tmp_path / "base"


def _build(
    out: Path,
    seed: int = 1,
    base_model: str = "Qwen/Qwen3-8B",
) -> dict:
    return build_zero_adapter(out, _TINY, seed, _REVISION, base_model)


def test_zero_adapter_matches_base_logits_and_its_a_is_loaded(tmp_path: Path) -> None:
    base_dir = _tiny_base(tmp_path)
    _build(tmp_path / "zero", base_model=str(base_dir))
    base = Qwen3ForCausalLM.from_pretrained(base_dir).eval()
    with torch.no_grad():
        expected = base(_TOKENS).logits
        wrapped = PeftModel.from_pretrained(base, tmp_path / "zero").eval()
        got = wrapped(_TOKENS).logits
    assert torch.equal(got, expected)
    # PEFT loads with strict=False and its own init already zeroes B, so equal logits alone
    # would pass with every key misnamed. The file's A must be what the model holds.
    saved = load_file(str(tmp_path / "zero" / "adapter_model.safetensors"))
    loaded = {
        name.replace(".default", ""): param
        for name, param in wrapped.state_dict().items()
        if "lora_A" in name
    }
    file_a = {name: t for name, t in saved.items() if "lora_A" in name}
    assert len(file_a) == 2 * _TINY["num_hidden_layers"]
    for name, tensor in file_a.items():
        assert torch.equal(loaded[name], tensor), name


def test_nonzero_b_changes_logits(tmp_path: Path) -> None:
    """The other side: the same files with one B entry set do change the output."""
    base_dir = _tiny_base(tmp_path)
    _build(tmp_path / "zero", base_model=str(base_dir))
    weights = tmp_path / "zero" / "adapter_model.safetensors"
    tensors = load_file(str(weights))
    tensors[next(k for k in tensors if "lora_B" in k)][0, 0] = 1.0
    save_file(tensors, str(weights))
    base = Qwen3ForCausalLM.from_pretrained(base_dir).eval()
    with torch.no_grad():
        expected = base(_TOKENS).logits
        changed = PeftModel.from_pretrained(base, tmp_path / "zero").eval()(_TOKENS).logits
    assert not torch.equal(changed, expected)


def test_same_files_as_an_adapter_peft_saves(tmp_path: Path) -> None:
    """Keys, shapes, dtypes and config fields match what PEFT writes for a trained adapter."""
    torch.manual_seed(0)
    model = get_peft_model(
        Qwen3ForCausalLM(Qwen3Config(**_TINY)),
        LoraConfig(
            revision=_REVISION,
            r=zero_adapter.LORA_R,
            lora_alpha=zero_adapter.LORA_ALPHA,
            lora_dropout=zero_adapter.LORA_DROPOUT,
            bias="none",
            target_modules=list(zero_adapter.TARGET_MODULES),
            task_type="CAUSAL_LM",
        ),
    )
    model.save_pretrained(tmp_path / "peft")
    _build(tmp_path / "zero")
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
    assert sorted(our_config["target_modules"]) == sorted(ref_config["target_modules"])


def test_recipe_matches_trainings() -> None:
    """The control must take the same LoRA path as the candidates it is the noise floor for."""
    from tunecheck.training.smoke_qlora import RECIPE

    assert zero_adapter.LORA_R == RECIPE.lora_r
    assert zero_adapter.LORA_ALPHA == RECIPE.lora_alpha
    assert zero_adapter.LORA_DROPOUT == RECIPE.lora_dropout
    assert zero_adapter.TARGET_MODULES == tuple(RECIPE.target_modules)
    assert RECIPE.bias == "none" and RECIPE.task_type == "CAUSAL_LM"


def test_every_b_is_zero_and_shapes_follow_the_config() -> None:
    tensors = zero_adapter_tensors(_TINY, seed=3)
    assert len(tensors) == 2 * 2 * _TINY["num_hidden_layers"]
    for name, tensor in tensors.items():
        assert bool(tensor.any()) == ("lora_A" in name)
    q = "base_model.model.model.layers.0.self_attn.q_proj"
    v = "base_model.model.model.layers.0.self_attn.v_proj"
    assert tensors[f"{q}.lora_A.weight"].shape == (8, 32)
    assert tensors[f"{q}.lora_B.weight"].shape == (32, 8)
    assert tensors[f"{v}.lora_B.weight"].shape == (16, 8)


def test_seeds_give_different_identities_and_same_seed_repeats(tmp_path: Path) -> None:
    one = _build(tmp_path / "a", seed=1)
    again = _build(tmp_path / "b", seed=1)
    other = _build(tmp_path / "c", seed=2)
    assert one["adapter_revision"] == again["adapter_revision"]
    assert one["adapter_revision"] != other["adapter_revision"]


def test_rebuild_in_another_process_gives_the_same_identity(tmp_path: Path) -> None:
    """PEFT saves target_modules from a set, whose order changes with Python's hash seed."""
    model_config = tmp_path / "config.json"
    model_config.write_text(json.dumps(_TINY))
    revisions = []
    for hash_seed in _HASH_SEEDS:
        out = tmp_path / f"hash{hash_seed}"
        command = [sys.executable, "-m", "experiments.zero_adapter", "--seed", "1"]
        command += ["--out", str(out), "--model-config", str(model_config)]
        command += ["--base-revision", _REVISION]
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        subprocess.run(command, check=True, env=env, cwd=Path(__file__).parents[2])
        saved = json.loads((out / "adapter_config.json").read_text())
        assert saved["target_modules"] == ["q_proj", "v_proj"]
        revisions.append(f"sha256:{adapter_digest(out)}")
    assert len(set(revisions)) == 1


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_pilot_adapters_rebuild_to_the_served_hashes(tmp_path: Path, seed: int) -> None:
    """The promise in experiments/eval2-pilot.md.

    If a PEFT upgrade fails this, the weights may be the same: PEFT's version is in the
    hashed config. Update the version the guide names; never edit the build records.
    """
    record = build_zero_adapter(tmp_path / "zero", _QWEN3_8B, seed, _REVISION)
    served = json.loads((_PILOT_RESULTS / f"u{seed}.build.json").read_text())
    assert served["seed"] == seed
    assert record["adapter_revision"] == served["adapter_revision"]


def test_training_folder_check_accepts_it(tmp_path: Path) -> None:
    record = _build(tmp_path / "zero")
    folder = tmp_path / "zero"
    assert record["adapter_revision"] == f"sha256:{adapter_digest(folder)}"
    result = check_adapter_folder(
        folder,
        model_id="Qwen/Qwen3-8B",
        adapter_revision=record["adapter_revision"],
        base_revision=_REVISION,
    )
    assert result["verified"], result["errors"]


def test_training_folder_check_refuses_hub_leftovers(tmp_path: Path) -> None:
    """Why the guide downloads with fetch_adapter: extra files fail the serving check."""
    record = _build(tmp_path / "zero")
    (tmp_path / "zero" / ".gitattributes").write_text("*.safetensors filter=lfs\n")
    result = check_adapter_folder(
        tmp_path / "zero",
        model_id="Qwen/Qwen3-8B",
        adapter_revision=record["adapter_revision"],
        base_revision=_REVISION,
    )
    assert not result["verified"]


def test_build_record_stays_outside_the_folder(tmp_path: Path) -> None:
    record = _build(tmp_path / "zero")
    assert sorted(p.name for p in (tmp_path / "zero").iterdir()) == [
        "adapter_config.json",
        "adapter_model.safetensors",
    ]
    saved = json.loads((tmp_path / "zero.build.json").read_text())
    assert saved == record
    assert saved["lora_b_all_zero"] is True
    assert saved["seed"] == 1


@pytest.mark.parametrize("revision", ["main", "", "B968826D9C46DD6066D109EABC6255188DE91218"])
def test_refuses_a_revision_that_is_not_a_commit(tmp_path: Path, revision: str) -> None:
    with pytest.raises(ValueError):
        build_zero_adapter(tmp_path / "zero", _TINY, 1, revision)
    assert not (tmp_path / "zero").exists()


def test_refuses_a_folder_that_holds_files(tmp_path: Path) -> None:
    _build(tmp_path / "zero")
    with pytest.raises(FileExistsError):
        _build(tmp_path / "zero", seed=2)


def test_refuses_an_out_path_that_is_a_file(tmp_path: Path) -> None:
    (tmp_path / "zero").write_text("not a folder")
    with pytest.raises(FileExistsError):
        _build(tmp_path / "zero")


def test_refuses_when_the_build_record_exists(tmp_path: Path) -> None:
    (tmp_path / "zero.build.json").write_text("{}")
    with pytest.raises(FileExistsError):
        _build(tmp_path / "zero")


def test_refuses_a_config_missing_sizes(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        build_zero_adapter(tmp_path / "zero", {"hidden_size": 32}, 1, _REVISION)
