"""Check that the pinned ModelLens finds the layers of a Qwen3 model.

The probe reads activations from each transformer block, so an empty layer list
would make every later analysis run on nothing. The first test builds a tiny
random Qwen3 from a config (no download) and always runs. The second loads the
real Qwen3-0.6B from Hugging Face (about 1.2 GB) and runs only when
TUNECHECK_RUN_DOWNLOADS=1.
"""

import os

import pytest
from modellens import ModelLens
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM


def _check_layers(
    model: Qwen3ForCausalLM,
) -> None:
    """Assert ModelLens sees one block, one attention and one MLP per layer."""
    num_layers = model.config.num_hidden_layers
    lens = ModelLens(model)

    assert lens.adapter.type_of_adapter == "huggingface"
    blocks = lens.adapter.get_sequential_layers()
    assert blocks == [f"model.layers.{i}" for i in range(num_layers)]
    assert len(lens.patchable_layers()) == 2 * num_layers


def test_tiny_qwen3_layers_found() -> None:
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    _check_layers(Qwen3ForCausalLM(config))


@pytest.mark.skipif(
    os.environ.get("TUNECHECK_RUN_DOWNLOADS") != "1",
    reason="downloads Qwen3-0.6B; set TUNECHECK_RUN_DOWNLOADS=1 to run",
)
def test_real_qwen3_layers_found() -> None:
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
    assert model.config.model_type == "qwen3"
    _check_layers(model)
