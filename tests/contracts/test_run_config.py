"""RunConfig: the plan's example builds, and configs that could mislead a run are rejected."""

from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from tunecheck.contracts import RunConfig

# The example run config from plan section 5, with its placeholders filled in.
PLAN_EXAMPLE = """
base_model: Qwen/Qwen3-8B
thinking_mode: off
workflow: customer_support_v1
candidate:
  source: train
  dataset: support-tickets@abc123
  recipe: qlora_v1
eval:
  suite: customer_support_v1@f00d
  decoding: greedy
precision: bf16
"""


@pytest.fixture
def data() -> dict[str, Any]:
    return yaml.safe_load(PLAN_EXAMPLE)


def test_the_plan_example_builds(data: dict[str, Any]) -> None:
    config = RunConfig.model_validate(data)
    assert config.thinking_mode is False
    assert config.schema_version == 1


def test_a_config_survives_a_json_round_trip(data: dict[str, Any]) -> None:
    config = RunConfig.model_validate(data)
    assert RunConfig.model_validate_json(config.model_dump_json()) == config


def test_an_existing_adapter_builds_with_no_suite_chosen_yet(data: dict[str, Any]) -> None:
    data["candidate"] = {"source": "existing_adapter", "adapter": "org/adapter@1a2b"}
    del data["eval"]
    config = RunConfig.model_validate(data)
    assert config.eval.suite is None
    assert config.eval.decoding == "greedy"


def test_seeded_decoding_builds(data: dict[str, Any]) -> None:
    data["eval"].update(decoding="seeded", seeds=[0, 1, 2])
    assert RunConfig.model_validate(data).eval.seeds == [0, 1, 2]


@pytest.mark.parametrize("field", ["base_model", "thinking_mode", "workflow", "precision"])
def test_a_required_setting_cannot_be_left_out(
    data: dict[str, Any],
    field: str,
) -> None:
    del data[field]
    with pytest.raises(ValidationError):
        RunConfig.model_validate(data)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"base_model": "Qwen/Qwen3-30B"}, "base_model"),
        ({"workflow": "Not A Workflow"}, "workflow"),
        ({"precision": "  "}, "precision"),
        ({"surprise": 1}, "surprise"),
        ({"schema_version": 2}, "schema_version"),
    ],
)
def test_a_bad_top_level_field_is_rejected(
    data: dict[str, Any],
    change: dict[str, Any],
    message: str,
) -> None:
    data.update(change)
    with pytest.raises(ValidationError, match=message):
        RunConfig.model_validate(data)


@pytest.mark.parametrize(
    "candidate",
    [
        {"source": "train"},
        {"source": "train", "dataset": "d@1"},
        {"source": "train", "recipe": "qlora_v1"},
        {"source": "train", "dataset": "d@1", "recipe": "qlora_v1", "adapter": "a"},
        {"source": "train", "dataset": "no-revision", "recipe": "qlora_v1"},
        {"source": "train", "dataset": "d@1", "recipe": "another_recipe"},
        {"source": "existing_adapter"},
        {"source": "existing_adapter", "adapter": "a", "dataset": "d@1"},
        {"source": "existing_adapter", "adapter": "a", "recipe": "qlora_v1"},
        {"source": "unknown", "adapter": "a"},
    ],
)
def test_a_candidate_that_contradicts_its_source_is_rejected(
    data: dict[str, Any],
    candidate: dict[str, Any],
) -> None:
    data["candidate"] = candidate
    with pytest.raises(ValidationError):
        RunConfig.model_validate(data)


@pytest.mark.parametrize(
    "eval_config",
    [
        {"decoding": "greedy", "seeds": [0]},
        {"decoding": "seeded"},
        {"decoding": "seeded", "seeds": []},
        {"decoding": "seeded", "seeds": [1, 1]},
        {"decoding": "beam"},
        {"suite": "no-revision"},
    ],
)
def test_bad_eval_settings_are_rejected(
    data: dict[str, Any],
    eval_config: dict[str, Any],
) -> None:
    data["eval"] = eval_config
    with pytest.raises(ValidationError):
        RunConfig.model_validate(data)


def test_a_suite_for_another_workflow_is_rejected(data: dict[str, Any]) -> None:
    data["eval"]["suite"] = "travel_booking_v1@f00d"
    with pytest.raises(ValidationError, match="not for workflow"):
        RunConfig.model_validate(data)


def test_a_built_config_cannot_be_changed(data: dict[str, Any]) -> None:
    config = RunConfig.model_validate(data)
    with pytest.raises(ValidationError):
        config.base_model = "Qwen/Qwen3-4B"
