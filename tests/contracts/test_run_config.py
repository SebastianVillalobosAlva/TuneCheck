"""RunConfig: the plan's example builds, and configs that could mislead a run are rejected."""

import re
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from tunecheck.contracts import RunConfig

# The example run config from plan section 5, with its placeholders filled in.
PLAN_EXAMPLE = """
base_model: Qwen/Qwen3-8B
base_revision: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
thinking_mode: off
workflow: customer_support_v1
candidate:
  source: train
  dataset: org/support-tickets@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
  recipe: qlora_v1
eval:
  suite: customer_support_v1@f00d
  decoding: greedy
precision: bf16
"""


COMMIT = "a" * 40
BASE_COMMIT = "b" * 40
DATASET = f"org/data@{COMMIT}"
ADAPTER = f"org/adapter@{COMMIT}"


@pytest.fixture
def data() -> dict[str, Any]:
    return yaml.safe_load(PLAN_EXAMPLE)


def test_the_plan_example_builds(data: dict[str, Any]) -> None:
    config = RunConfig.model_validate(data)
    assert config.thinking_mode is False
    assert config.schema_version == 2
    assert config.eval.max_server_errors_per_case == 2


def test_a_config_survives_a_json_round_trip(data: dict[str, Any]) -> None:
    config = RunConfig.model_validate(data)
    assert RunConfig.model_validate_json(config.model_dump_json()) == config


def test_an_existing_adapter_builds_with_no_suite_chosen_yet(data: dict[str, Any]) -> None:
    data["candidate"] = {"source": "existing_adapter", "adapter": ADAPTER}
    del data["eval"]
    config = RunConfig.model_validate(data)
    assert config.eval.suite is None
    assert config.eval.decoding == "greedy"


def test_seeded_decoding_builds(data: dict[str, Any]) -> None:
    data["eval"].update(decoding="seeded", seeds=[0, 1, 2])
    assert RunConfig.model_validate(data).eval.seeds == [0, 1, 2]


@pytest.mark.parametrize(
    "field", ["base_model", "base_revision", "thinking_mode", "workflow", "precision"]
)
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
        ({"schema_version": 3}, "schema_version"),
        ({"schema_version": "2"}, "schema_version"),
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
        {"source": "train", "dataset": DATASET},
        {"source": "train", "recipe": "qlora_v1"},
        {"source": "train", "dataset": DATASET, "recipe": "qlora_v1", "adapter": ADAPTER},
        {"source": "train", "dataset": "no-revision", "recipe": "qlora_v1"},
        {"source": "train", "dataset": DATASET, "recipe": "another_recipe"},
        {
            "source": "train",
            "dataset": DATASET,
            "recipe": "qlora_v1",
            "sealed_mapping_sha256": "0" * 64,
        },
        {"source": "existing_adapter"},
        {"source": "existing_adapter", "adapter": ADAPTER, "dataset": DATASET},
        {"source": "existing_adapter", "adapter": ADAPTER, "recipe": "qlora_v1"},
        {"source": "unknown", "adapter": ADAPTER},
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


BAD_REFS = [
    "org/data@main",
    "org/data@latest",
    "org/data@" + "a" * 7,
    "org/data@" + "A" * 40,
    "org/data@" + "a" * 39,
    "org/data@" + "a" * 41,
    "org/data@" + "g" * 40,
    "org/data" + "a" * 40,
    "org/data@",
    "@" + "a" * 40,
    "/data@" + "a" * 40,
    "data@" + "a" * 40,
    "org/data @" + "a" * 40,
]


@pytest.mark.parametrize("ref", BAD_REFS + ["latest"])
def test_an_adapter_that_is_not_repo_at_full_commit_is_rejected(
    data: dict[str, Any],
    ref: str,
) -> None:
    data["candidate"] = {"source": "existing_adapter", "adapter": ref}
    with pytest.raises(ValidationError, match="adapter"):
        RunConfig.model_validate(data)


@pytest.mark.parametrize("ref", BAD_REFS)
def test_a_dataset_that_is_not_repo_at_full_commit_is_rejected(
    data: dict[str, Any],
    ref: str,
) -> None:
    data["candidate"]["dataset"] = ref
    with pytest.raises(ValidationError, match="dataset"):
        RunConfig.model_validate(data)


@pytest.mark.parametrize(
    "ref", [f"org/data@{COMMIT}", f"o.w-n/n_a.me@{'0123456789abcdef' * 2 + '01234567'}"]
)
def test_a_repo_at_full_commit_is_accepted(
    data: dict[str, Any],
    ref: str,
) -> None:
    data["candidate"]["dataset"] = ref
    assert RunConfig.model_validate(data).candidate.dataset == ref


@pytest.mark.parametrize("revision", ["main", "b" * 7, "B" * 40, "b" * 39, "b" * 41, "", None])
def test_a_base_revision_that_is_not_a_full_commit_is_rejected(
    data: dict[str, Any],
    revision: Any,
) -> None:
    data["base_revision"] = revision
    with pytest.raises(ValidationError, match="base_revision"):
        RunConfig.model_validate(data)


def test_a_sealed_adapter_builds_and_a_bad_digest_does_not(data: dict[str, Any]) -> None:
    candidate = {"source": "existing_adapter", "adapter": ADAPTER}
    data["candidate"] = candidate | {"sealed_mapping_sha256": "0" * 64}
    assert RunConfig.model_validate(data).candidate.sealed_mapping_sha256 == "0" * 64
    for bad in ["0" * 63, "sha256:" + "0" * 64, "G" * 64]:
        data["candidate"] = candidate | {"sealed_mapping_sha256": bad}
        with pytest.raises(ValidationError, match="sealed_mapping_sha256"):
            RunConfig.model_validate(data)


def test_revision_is_a_sha256_that_ignores_field_order(data: dict[str, Any]) -> None:
    first = RunConfig.model_validate(data)
    reordered = RunConfig.model_validate(dict(reversed(list(data.items()))))
    assert first.revision() == reordered.revision()
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", first.revision())


def test_revision_is_the_same_after_a_json_round_trip(data: dict[str, Any]) -> None:
    config = RunConfig.model_validate(data)
    again = RunConfig.model_validate_json(config.model_dump_json())
    assert again.revision() == config.revision()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("base_model",), "Qwen/Qwen3-4B"),
        (("base_revision",), "c" * 40),
        (("thinking_mode",), True),
        (("workflow",), "other_v1"),
        (("precision",), "fp16"),
        (("candidate", "dataset"), f"org/data@{'c' * 40}"),
        (("candidate", "recipe"), None),
        (("eval", "suite"), None),
        (("eval", "decoding"), "seeded"),
    ],
)
def test_changing_any_field_changes_the_revision(
    data: dict[str, Any],
    path: tuple[str, ...],
    value: Any,
) -> None:
    before = RunConfig.model_validate(data).revision()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    if path == ("eval", "decoding"):
        data["eval"]["seeds"] = [0]
    if path == ("workflow",):
        data["eval"]["suite"] = "other_v1@f00d"
    if path == ("candidate", "recipe"):
        # recipe is required when training; switch to an adapter instead.
        data["candidate"] = {"source": "existing_adapter", "adapter": ADAPTER}
    assert RunConfig.model_validate(data).revision() != before


def test_a_saved_version_1_config_still_loads_with_the_old_ceiling(data: dict[str, Any]) -> None:
    data["schema_version"] = 1
    config = RunConfig.model_validate(data)
    assert config.schema_version == 1
    assert config.eval.max_server_errors_per_case == 2


def test_a_version_1_config_saved_with_the_default_ceiling_still_loads(
    data: dict[str, Any],
) -> None:
    # A v1 config dumped after schema 2 carries the field, with the default.
    data["schema_version"] = 1
    data["eval"]["max_server_errors_per_case"] = 2
    assert RunConfig.model_validate(data).schema_version == 1


def test_a_version_1_config_cannot_set_a_ceiling(data: dict[str, Any]) -> None:
    data["schema_version"] = 1
    data["eval"]["max_server_errors_per_case"] = 5
    with pytest.raises(ValidationError, match="schema_version 1"):
        RunConfig.model_validate(data)


@pytest.mark.parametrize("ceiling", [0, 1, 10])
def test_a_server_error_ceiling_of_zero_or_more_builds(
    data: dict[str, Any],
    ceiling: int,
) -> None:
    data["eval"]["max_server_errors_per_case"] = ceiling
    assert RunConfig.model_validate(data).eval.max_server_errors_per_case == ceiling


@pytest.mark.parametrize("ceiling", [-1, 1.5, "2", None, True])
def test_a_bad_server_error_ceiling_is_rejected(
    data: dict[str, Any],
    ceiling: Any,
) -> None:
    data["eval"]["max_server_errors_per_case"] = ceiling
    with pytest.raises(ValidationError, match="max_server_errors_per_case"):
        RunConfig.model_validate(data)


def test_the_ceiling_changes_the_config_revision(data: dict[str, Any]) -> None:
    default = RunConfig.model_validate(data)
    data["eval"]["max_server_errors_per_case"] = 3
    assert RunConfig.model_validate(data).revision() != default.revision()


# The revision RunConfig gave this config before schema_version 2 existed
# (main at the merge of #97), so runs saved then keep their revision.
_VERSION_1 = {
    "schema_version": 1,
    "base_model": "Qwen/Qwen3-8B",
    "base_revision": "0" * 40,
    "thinking_mode": False,
    "workflow": "customer_support_v1",
    "candidate": {
        "source": "existing_adapter",
        "adapter": f"tunecheck/fake-adapter@{'0' * 40}",
    },
    "eval": {"suite": None, "decoding": "greedy", "seeds": []},
    "precision": "n/a",
}
_VERSION_1_REVISION = "sha256:5994b4d274b9cecaa30707978cd5d12392b58e93be073c3fece82f4b9c2e0291"


def test_a_version_1_config_keeps_the_revision_it_was_saved_with() -> None:
    assert RunConfig.model_validate(_VERSION_1).revision() == _VERSION_1_REVISION


def test_the_same_config_as_version_2_has_another_revision() -> None:
    version_2 = RunConfig.model_validate({**_VERSION_1, "schema_version": 2})
    assert version_2.revision() != _VERSION_1_REVISION
