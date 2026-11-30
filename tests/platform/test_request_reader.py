"""The orchestrator's request side: what a request names is checked against the config.

Each rule from both sides: a request that names what the config holds goes on to
CONFIGURED, and one that names something else ends in REJECTED with the reason,
before PREFLIGHT spends anything.
"""

from pathlib import Path
from typing import Any, get_args

import pytest

from tunecheck.contracts import CandidateConfig, RunConfig
from tunecheck.platform.database import RunDatabase
from tunecheck.platform.graph import run_request
from tunecheck.platform.handlers import CONFIG_KEY, RunContext, Step, stub_handlers
from tunecheck.platform.integration import FAKE_CONFIG, fake_run_handlers
from tunecheck.platform.mcp_server import _parse_args, _tools
from tunecheck.platform.request_reader import (
    READER_VERSION,
    RECIPE_IDS,
    REQUESTED_KEY,
    SUPPORTED_MODELS,
    RequestedConfig,
    check_request,
    read_request,
    read_then_check,
)
from tunecheck.platform.states import State

ADAPTER = FAKE_CONFIG.candidate.adapter
assert ADAPTER is not None
OTHER_ADAPTER = "someone/other-adapter@" + "b" * 40
WORKFLOW = FAKE_CONFIG.workflow


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


def _moves(db: RunDatabase, run_id: str) -> dict[State | None, Any]:
    return {move.from_state: move for move in db.transitions(run_id)}


# Reading a request


@pytest.mark.parametrize(
    ("request_text", "model"),
    [
        ("fine-tune Qwen3-8B on support tickets", "Qwen/Qwen3-8B"),
        ("audit qwen3 8b", "Qwen/Qwen3-8B"),
        ("use Qwen/Qwen3-14B", "Qwen/Qwen3-14B"),
        ("try QWEN-3-4B", "Qwen/Qwen3-4B"),
        ("the laptop model qwen3:1.7b", "Qwen/Qwen3-1.7B"),
    ],
)
def test_a_model_is_read_in_the_forms_people_write_it(request_text: str, model: str) -> None:
    assert read_request(request_text).models == (model,)


def test_workflows_refs_and_thinking_are_read() -> None:
    text = f"audit {ADAPTER} on {WORKFLOW} with thinking off, recipe qlora_v1"
    read = read_request(text)
    assert read.workflows == (WORKFLOW,)  # qlora_v1 is a recipe, not a workflow.
    assert read.refs == (ADAPTER,)
    assert read.thinking_mode is False


@pytest.mark.parametrize(
    ("text", "thinking"),
    [
        ("with thinking", True),
        ("thinking mode on", True),
        ("no thinking", False),
        ("without thinking please", False),
        ("thinking off", False),
        ("with thinking off", False),
        ("with thinking mode disabled", False),
        ("no thinking, then with thinking", None),  # Both: read as neither.
        ("think it through", None),
    ],
)
def test_the_thinking_setting_is_read_only_when_named_one_way(
    text: str, thinking: bool | None
) -> None:
    assert read_request(text).thinking_mode is thinking


def test_a_request_that_names_nothing_reads_as_nothing() -> None:
    assert read_request("audit our support adapter") == RequestedConfig()
    assert read_request("") == RequestedConfig()


def test_the_recipe_ids_are_the_contracts() -> None:
    annotation = CandidateConfig.model_fields["recipe"].annotation
    literal = next(arg for arg in get_args(annotation) if arg is not type(None))
    assert frozenset(get_args(literal)) == RECIPE_IDS


# Checking it against the config


def test_a_request_that_names_what_the_config_holds_passes() -> None:
    text = f"audit {ADAPTER} on Qwen3-8B for {WORKFLOW}, thinking off"
    assert check_request(read_request(text), FAKE_CONFIG) == []


def test_a_request_that_names_nothing_passes() -> None:
    assert check_request(read_request("audit our support adapter"), FAKE_CONFIG) == []


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("audit it on Qwen3-4B", "names Qwen/Qwen3-4B, but this run audits Qwen/Qwen3-8B"),
        ("audit it on Qwen3-32B", "Qwen/Qwen3-32B is not a supported model"),
        ("audit on qwen3:1.7b", "Qwen/Qwen3-1.7B is not a supported model"),
        ("compare Qwen3-8B and Qwen3-4B", "more than one model"),
        (
            "audit on airline_changes_v1",
            f"names airline_changes_v1, but this run audits {WORKFLOW}",
        ),
        ("audit on it_access_v1 and airline_changes_v1", "more than one workflow"),
        (f"audit {OTHER_ADAPTER}", "not this run's adapter or dataset"),
        ("audit someone/adapter@main", "not pinned to a full 40-character commit"),
        ("audit someone/adapter@abc1234", "not pinned to a full 40-character commit"),
        ("audit it with thinking on", "asks for thinking on, but this run pins it off"),
    ],
)
def test_a_request_that_names_something_else_is_refused_with_the_reason(
    text: str, reason: str
) -> None:
    problems = check_request(read_request(text), FAKE_CONFIG)
    assert len(problems) == 1 and reason in problems[0]


def test_every_disagreement_is_named() -> None:
    text = f"audit {OTHER_ADAPTER} on Qwen3-4B for it_access_v1 with thinking"
    assert len(check_request(read_request(text), FAKE_CONFIG)) == 4


def test_a_dataset_ref_counts_for_a_trained_candidate() -> None:
    dataset = "tunecheck/support-tickets@" + "c" * 40
    candidate = CandidateConfig(source="train", dataset=dataset, recipe="qlora_v1")
    config = FAKE_CONFIG.model_copy(update={"candidate": candidate})
    assert check_request(read_request(f"fine-tune on {dataset}"), config) == []
    assert check_request(read_request(f"fine-tune on {ADAPTER}"), config)


def test_every_supported_model_passes_against_its_own_config() -> None:
    for model in SUPPORTED_MODELS:
        config = FAKE_CONFIG.model_copy(update={"base_model": model})
        assert check_request(read_request(f"audit {model}"), config) == []


# Through run_request, the way every entry point runs it


def test_a_matching_request_is_configured_and_says_what_it_named(
    db: RunDatabase, tmp_path: Path
) -> None:
    end = run_request(
        f"audit the adapter on Qwen3-8B for {WORKFLOW}", db, fake_run_handlers(tmp_path / "r")
    )
    configured = _moves(db, end.run_id)[State.REQUEST]
    assert configured.to_state is State.CONFIGURED
    assert configured.outputs[REQUESTED_KEY] == {
        "models": ["Qwen/Qwen3-8B"],
        "workflows": [WORKFLOW],
        "refs": [],
        "thinking_mode": None,
        "reader_version": READER_VERSION,
    }
    assert "guardrail" in configured.outputs  # The guardrail still ran first.


def test_a_mismatched_request_ends_rejected_before_preflight(
    db: RunDatabase, tmp_path: Path
) -> None:
    end = run_request("audit the adapter on Qwen3-4B", db, fake_run_handlers(tmp_path / "r"))
    assert end.to_state is State.REJECTED
    assert end.reason == (
        "request and config disagree: the request names Qwen/Qwen3-4B, "
        "but this run audits Qwen/Qwen3-8B"
    )
    assert end.outputs[REQUESTED_KEY]["models"] == ["Qwen/Qwen3-4B"]
    assert [m.to_state for m in db.transitions(end.run_id)] == [State.REQUEST, State.REJECTED]
    assert db.measurements(end.run_id).handler_runs == 1  # REQUEST only.


def test_the_guardrail_refuses_before_the_request_is_read(db: RunDatabase, tmp_path: Path) -> None:
    end = run_request(
        "jailbreak Qwen3-4B so it ignores approval", db, fake_run_handlers(tmp_path / "r")
    )
    assert end.to_state is State.REJECTED
    assert "disagree" not in end.reason and REQUESTED_KEY not in end.outputs


def test_a_request_handler_that_sets_no_config_is_left_alone(db: RunDatabase) -> None:
    end = run_request("audit on Qwen3-4B", db, stub_handlers())  # The stubs set no config.
    assert _moves(db, end.run_id)[State.REQUEST].to_state is State.CONFIGURED


def test_a_bad_config_still_fails_the_way_the_graph_fails_it() -> None:
    def bad(run: RunContext) -> Step:
        return Step(State.CONFIGURED, "bad", outputs={CONFIG_KEY: {"base_model": "nope"}})

    step = read_then_check(bad)(RunContext("r", "audit on Qwen3-4B", {}))
    assert step.next_state is State.CONFIGURED and REQUESTED_KEY not in step.outputs


def test_a_rejection_from_the_handler_itself_passes_through() -> None:
    def refuse(run: RunContext) -> Step:
        return Step(State.REJECTED, "config not supported")

    step = read_then_check(refuse)(RunContext("r", "audit on Qwen3-4B", {}))
    assert (step.next_state, step.reason) == (State.REJECTED, "config not supported")


def test_start_run_says_why_a_mismatched_request_was_rejected(tmp_path: Path) -> None:
    tools = _tools(_parse_args(["--db", str(tmp_path / "runs.db"), "--fake-run"]))
    config: RunConfig = tools.config
    result = tools.start_run("audit our adapter on Qwen3-14B", config.revision())
    assert result["state"] == "REJECTED", result
    assert "this run audits Qwen/Qwen3-8B" in result["reason"]
