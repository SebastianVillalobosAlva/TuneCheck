"""merge_adapter: a good adapter merges into a checked checkpoint; a bad one is refused.

Every test uses a tiny random Qwen3 model built on the spot, so nothing is
downloaded and no GPU is needed.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from modellens import ModelLens
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from tunecheck.training import merge_adapter as merging
from tunecheck.training.merge_adapter import (
    MANIFEST_FILE,
    fake_merged_checkpoint,
    fetch_adapter,
    merge_adapter,
)
from tunecheck.training.provenance import adapter_digest

COMMIT = "a" * 40


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A tiny base model and a LoRA adapter trained on nothing but nonzero."""
    root = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    merging._tiny_base(root / "base")
    merging._tiny_adapter(root / "base", root / "adapter")
    return root / "base", root / "adapter"


@pytest.fixture
def adapter(tiny: tuple[Path, Path], tmp_path: Path) -> Path:
    """A copy of the adapter that a test may change."""
    return Path(shutil.copytree(tiny[1], tmp_path / "adapter"))


def _merge(
    tiny: tuple[Path, Path],
    adapter_dir: Path,
    output_dir: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    return merge_adapter(
        adapter_dir,
        output_dir,
        base_model=str(tiny[0]),
        base_revision=COMMIT,
        dtype=kwargs.pop("dtype", "fp32"),
        **kwargs,
    )


def test_a_good_adapter_merges_into_a_plain_checked_model(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    out = tmp_path / "merged"
    manifest = _merge(tiny, adapter, out, adapter_repo="o/n", adapter_hub_revision="b" * 40)
    assert json.loads((out / MANIFEST_FILE).read_text()) == manifest
    assert manifest["adapter_digest"] == f"sha256:{adapter_digest(adapter)}"
    assert manifest["adapter_merged"] is True
    assert manifest["merged_dtype"] == "fp32"
    assert manifest["fake"] is False
    assert (manifest["adapter_repo"], manifest["adapter_hub_revision"]) == ("o/n", "b" * 40)
    assert manifest["lora_b_matrices"] == 4  # q_proj and v_proj in 2 layers
    assert manifest["merge_logit_max_abs_diff"] < 1e-4
    reloaded = AutoModelForCausalLM.from_pretrained(str(out))
    assert not [name for name, _ in reloaded.named_modules() if "lora" in name]
    assert len(ModelLens(reloaded).layer_names()) == manifest["layer_count"] > 0
    assert set(manifest["merged_files_sha256"]) >= {"model.safetensors", "tokenizer.json"}


def test_the_merge_changes_the_adapted_weights_and_only_those(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    _merge(tiny, adapter, tmp_path / "merged")
    base = load_file(str(tiny[0] / "model.safetensors"))
    merged = load_file(str(tmp_path / "merged" / "model.safetensors"))
    changed = sorted(name for name in base if not torch.equal(base[name], merged[name]))
    assert changed == [f"model.layers.{i}.self_attn.{p}_proj.weight" for i in (0, 1) for p in "qv"]


def test_merged_logits_match_the_unmerged_model(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    _merge(tiny, adapter, tmp_path / "merged")
    tokens = torch.arange(10).unsqueeze(0)
    unmerged = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(str(tiny[0])), str(adapter)
    )
    merged = AutoModelForCausalLM.from_pretrained(str(tmp_path / "merged"))
    with torch.no_grad():
        difference = (unmerged(input_ids=tokens).logits - merged(input_ids=tokens).logits).abs()
    assert float(difference.max()) < 1e-4


def test_bf16_is_the_default_and_is_recorded(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    manifest = merge_adapter(
        adapter, tmp_path / "merged", base_model=str(tiny[0]), base_revision=COMMIT
    )
    assert manifest["merged_dtype"] == "bf16"
    config = json.loads((tmp_path / "merged" / "config.json").read_text())
    assert config["dtype"] == "bfloat16"


def test_an_existing_output_folder_is_never_overwritten(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    out = tmp_path / "merged"
    out.mkdir()
    (out / "keep.txt").write_text("earlier checkpoint")
    with pytest.raises(FileExistsError):
        _merge(tiny, adapter, out)
    assert (out / "keep.txt").read_text() == "earlier checkpoint"


def test_the_expected_digest_must_match(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    good = f"sha256:{adapter_digest(adapter)}"
    assert _merge(tiny, adapter, tmp_path / "a", expected_digest=good)["adapter_digest"] == good
    with pytest.raises(ValueError, match="does not match the expected"):
        _merge(tiny, adapter, tmp_path / "b", expected_digest="sha256:" + "0" * 64)
    assert not (tmp_path / "b").exists()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("base_model_name_or_path", "Qwen/Qwen3-4B", "adapter was trained on"),
        ("revision", "c" * 40, "names base revision"),
    ],
)
def test_an_adapter_for_another_base_is_refused(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
    key: str,
    value: str,
    message: str,
) -> None:
    config_path = adapter / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config_path.write_text(json.dumps(config | {key: value}))
    with pytest.raises(ValueError, match=message):
        _merge(tiny, adapter, tmp_path / "merged")


def test_an_adapter_that_changes_nothing_is_refused(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    weights_path = adapter / "adapter_model.safetensors"
    weights = load_file(str(weights_path))
    zeroed = {k: torch.zeros_like(v) if "lora_B" in k else v for k, v in weights.items()}
    save_file(zeroed, str(weights_path))
    with pytest.raises(ValueError, match="changes no weight"):
        _merge(tiny, adapter, tmp_path / "merged")


def test_a_stray_file_in_the_adapter_folder_is_refused(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    (adapter / "optimizer.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="not adapter files"):
        _merge(tiny, adapter, tmp_path / "merged")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dtype": "fp16"}, "dtype must be one of"),
        ({"base_revision": "main"}, "base_revision"),
        ({"adapter_hub_revision": "main"}, "adapter_hub_revision"),
        ({"expected_digest": "ab" * 32}, "expected_digest"),
    ],
)
def test_malformed_arguments_are_refused_before_any_work(
    tiny: tuple[Path, Path],
    tmp_path: Path,
    kwargs: dict[str, Any],
    message: str,
) -> None:
    arguments = {"base_model": str(tiny[0]), "base_revision": COMMIT} | kwargs
    with pytest.raises(ValueError, match=message):
        merge_adapter(tmp_path / "missing-adapter", tmp_path / "merged", **arguments)


def test_a_failed_check_leaves_no_checkpoint_behind(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_layers(model: Any) -> list[str]:
        raise ValueError("ModelLens finds no layers in the merged model")

    monkeypatch.setattr(merging, "_check_merged", no_layers)
    out = tmp_path / "out" / "merged"
    with pytest.raises(ValueError, match="no layers"):
        _merge(tiny, adapter, out)
    assert list(out.parent.iterdir()) == []


def test_a_model_still_wrapped_by_peft_fails_the_check(tiny: tuple[Path, Path]) -> None:
    wrapped = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(str(tiny[0])), str(tiny[1])
    )
    with pytest.raises(ValueError, match="still has adapter modules"):
        merging._check_merged(wrapped)


def test_the_training_quantization_is_read_only_from_a_matching_result(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    digest = f"sha256:{adapter_digest(adapter)}"
    result = {"adapter_revision": digest, "training_quantization": "nf4"}
    (adapter / "smoke-result.json").write_text(json.dumps(result))
    manifest = _merge(tiny, adapter, tmp_path / "a")
    assert manifest["adapter_training_quantization"] == "nf4"
    assert manifest["adapter_training_quantization_matched_by"] == "adapter_revision"
    result["adapter_revision"] = "sha256:" + "0" * 64
    (adapter / "smoke-result.json").write_text(json.dumps(result))
    manifest = _merge(tiny, adapter, tmp_path / "b")
    assert manifest["adapter_training_quantization"] is None
    assert manifest["adapter_training_quantization_matched_by"] is None


def _october_result(
    adapter: Path,
    base_model: str,
) -> dict[str, Any]:
    """The key layout of the October 2026 smoke-result.json, tied to this adapter."""
    weights = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    return {
        "base_model": base_model,
        "steps": 4,
        "losses": [5.82, 5.81, 5.23, 4.20],
        "elapsed_s": 5.24,
        "peak_gpu_memory_mib": 8394,
        "adapter_sha256": weights,
        "recipe": {"quantization": "nf4+double-quant", "compute_dtype": "bf16", "lora_r": 8},
    }


def test_an_october_smoke_result_gives_its_recipe_quantization(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
) -> None:
    result = _october_result(adapter, str(tiny[0]))
    (adapter / "smoke-result.json").write_text(json.dumps(result))
    manifest = _merge(tiny, adapter, tmp_path / "merged")
    assert manifest["adapter_training_quantization"] == "nf4+double-quant"
    assert manifest["adapter_training_quantization_matched_by"] == "adapter_sha256"
    assert manifest["merge_version"] == "training-merge-2"


def _october_case(
    result: dict[str, Any],
    case: str,
) -> None:
    if case == "other weights":
        result["adapter_sha256"] = "0" * 64
    elif case == "other base model":
        result["base_model"] = "Qwen/Qwen3-4B"
    elif case == "no base model":
        del result["base_model"]
    elif case == "recipe not a dict":
        result["recipe"] = "nf4+double-quant"
    elif case == "no recipe":
        del result["recipe"]
    elif case == "quantization not a string":
        result["recipe"]["quantization"] = 4
    elif case == "empty quantization":
        result["recipe"]["quantization"] = ""
    elif case == "quantization too long":
        result["recipe"]["quantization"] = "n" * 81
    elif case == "wrong adapter_revision":
        result["adapter_revision"] = "sha256:" + "0" * 64
    elif case == "null adapter_revision":
        result["adapter_revision"] = None


@pytest.mark.parametrize(
    "case",
    [
        "other weights",
        "other base model",
        "no base model",
        "recipe not a dict",
        "no recipe",
        "quantization not a string",
        "empty quantization",
        "quantization too long",
        "wrong adapter_revision",
        "null adapter_revision",
    ],
)
def test_older_keys_that_do_not_tie_to_this_adapter_give_nothing(
    tiny: tuple[Path, Path],
    adapter: Path,
    case: str,
) -> None:
    result = _october_result(adapter, str(tiny[0]))
    _october_case(result, case)
    (adapter / "smoke-result.json").write_text(json.dumps(result))
    digest = f"sha256:{adapter_digest(adapter)}"
    assert merging._training_quantization(adapter, digest, str(tiny[0])) == (None, None)


@pytest.mark.parametrize("text", ["{not json", "[]", '"nf4"', "null"])
def test_an_unreadable_smoke_result_records_nothing_and_the_merge_still_runs(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
    text: str,
) -> None:
    (adapter / "smoke-result.json").write_text(text)
    manifest = _merge(tiny, adapter, tmp_path / "merged")
    assert manifest["adapter_training_quantization"] is None
    assert manifest["adapter_training_quantization_matched_by"] is None
    assert (tmp_path / "merged" / MANIFEST_FILE).exists()


def test_the_fake_checkpoint_has_the_real_layout(tmp_path: Path) -> None:
    manifest = fake_merged_checkpoint(tmp_path / "fake")
    assert manifest["fake"] is True
    assert json.loads((tmp_path / "fake" / MANIFEST_FILE).read_text()) == manifest
    model = AutoModelForCausalLM.from_pretrained(str(tmp_path / "fake"))
    assert model.config.model_type == "qwen3"
    assert ModelLens(model).layer_names()


def test_fetch_adapter_asks_for_one_commit_and_the_adapter_files_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def download(**kwargs: Any) -> str:
        calls.append(kwargs)
        Path(kwargs["local_dir"]).mkdir(parents=True)
        return kwargs["local_dir"]

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    dest = fetch_adapter("Verness/tunecheck-qlora-smoke", COMMIT, tmp_path / "adapter")
    assert dest == tmp_path / "adapter"
    assert calls[0]["revision"] == COMMIT
    assert set(calls[0]["allow_patterns"]) == {
        "adapter_model.safetensors",
        "adapter_config.json",
        "smoke-result.json",
    }


@pytest.mark.parametrize("revision", ["main", "a" * 39, "A" * 40])
def test_fetch_adapter_refuses_a_moving_revision(tmp_path: Path, revision: str) -> None:
    with pytest.raises(ValueError, match="full 40-character Hub commit"):
        fetch_adapter("o/n", revision, tmp_path / "adapter")


def test_the_command_line_fetches_then_merges(
    tiny: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fetch(repo_id: str, revision: str, dest: Path) -> Path:
        return Path(shutil.copytree(tiny[1], dest))

    monkeypatch.setattr(merging, "fetch_adapter", fake_fetch)
    out = tmp_path / "merged"
    argv = ["merge", "--adapter-repo", "o/n", "--adapter-revision", "b" * 40]
    argv += ["--output-dir", str(out), "--base-model", str(tiny[0]), "--base-revision", COMMIT]
    monkeypatch.setattr(sys, "argv", [*argv, "--dtype", "fp32"])
    merging.main()
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    assert (manifest["adapter_repo"], manifest["adapter_hub_revision"]) == ("o/n", "b" * 40)


def test_a_merged_model_with_no_modellens_layers_is_refused(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ModelLens, "layer_names", lambda self: [])
    with pytest.raises(ValueError, match="ModelLens finds no layers"):
        _merge(tiny, adapter, tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


def test_non_finite_merged_logits_are_refused(
    tiny: tuple[Path, Path],
    adapter: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = merging._logits
    calls: list[int] = []

    def logits(model: Any) -> torch.Tensor:
        calls.append(1)
        values = real(model)
        return values if len(calls) == 1 else values * float("nan")

    monkeypatch.setattr(merging, "_logits", logits)
    with pytest.raises(ValueError, match="non-finite logits"):
        _merge(tiny, adapter, tmp_path / "merged")
