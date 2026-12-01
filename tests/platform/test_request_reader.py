"""The orchestrator's request side: what a request names is checked against the config.

Each rule from both sides: a request that names what the config holds goes on to
CONFIGURED, and one that names something else ends in REJECTED with the reason,
before PREFLIGHT spends anything.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

from tunecheck.contracts import CandidateConfig, RunConfig
from tunecheck.platform.database import RunDatabase
from tunecheck.platform.graph import run_request
from tunecheck.platform.handlers import CONFIG_KEY, RunContext, Step, stub_handlers
from tunecheck.platform.integration import FAKE_CONFIG, fake_run_handlers
from tunecheck.platform.mcp_server import _parse_args, _tools
from tunecheck.platform.request_reader import (
    CHECKED_KEY,
    READER_VERSION,
    REQUESTED_KEY,
    SUPPORTED_MODELS,
    RequestedConfig,
    check_request,
    known_workflows,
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
    assert read.workflows == (WORKFLOW,)  # qlora_v1 is no workflow file.
    assert read.refs == (ADAPTER,)
    assert read.thinking_mode is False


def test_only_workflows_that_exist_are_read() -> None:
    assert WORKFLOW in known_workflows()
    for text in (
        "results in python_v3 format",
        "we use prompt_v10 and schema_v2",
        "my adapter is support_adapter_v3",
        "following plan_v2",
    ):
        assert read_request(text).workflows == ()


def test_a_ref_at_the_end_of_a_sentence_keeps_its_full_stop_out() -> None:
    for end in (".", ",", ")", "!", ".)"):
        assert read_request(f"audit {ADAPTER}{end}").refs == (ADAPTER,)


def test_names_inside_a_ref_are_not_read_again() -> None:
    ref = "tunecheck/qwen3-4b-support_lora_v2@" + "a" * 40
    read = read_request(f"audit {ref}", workflows={"support_lora_v2"})
    assert (read.models, read.workflows, read.refs) == ((), (), (ref,))


@pytest.mark.parametrize(
    ("text", "thinking"),
    [
        ("thinking mode on", True),
        ("thinking: on", True),
        ("enable thinking", True),
        ("with thinking", None),  # Loose: not read.
        ("with thinking turned off", None),
        ("I'm thinking off-the-cuff", None),
        ("thinking: off", False),
        ("thinking=false", False),
        ("disable thinking", False),
        ("no thinking", False),
        ("without thinking please", False),
        ("thinking off", False),
        ("with thinking off", False),
        ("with thinking mode disabled", False),
        ("no thinking, then thinking on", None),  # Both: read as neither.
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


# Checking it against the config


def test_a_request_that_names_what_the_config_holds_passes() -> None:
    text = f"audit {ADAPTER} on Qwen3-8B for {WORKFLOW}, thinking off"
    assert check_request(read_request(text), FAKE_CONFIG) == []


def test_a_request_that_names_nothing_passes() -> None:
    assert check_request(read_request("audit our support adapter"), FAKE_CONFIG) == []


def test_the_base_model_pinned_as_preview_run_shows_it_passes() -> None:
    base = f"{FAKE_CONFIG.base_model}@{FAKE_CONFIG.base_revision}"
    assert check_request(read_request(f"audit {base} with {ADAPTER}."), FAKE_CONFIG) == []


def test_a_comparison_of_models_is_checked_on_nothing() -> None:
    for text in ("audit Qwen3-8B, not Qwen3-4B", "audit Qwen3-4B, not Qwen3-8B"):
        read = read_request(text)
        assert len(read.models) == 2 and check_request(read, FAKE_CONFIG) == []


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("compare Qwen3-8B and Qwen3-32B", "Qwen/Qwen3-32B is not a supported model"),
        ("compare qwen3:1.7b with Qwen3-32B", "Qwen/Qwen3-1.7B, Qwen/Qwen3-32B are not supported"),
    ],
)
def test_an_unsupported_model_is_refused_even_in_a_comparison(text: str, names: str) -> None:
    problems = check_request(read_request(text), FAKE_CONFIG)
    assert len(problems) == 1 and names in problems[0]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("audit it on Qwen3-4B", "names Qwen/Qwen3-4B, but this run audits Qwen/Qwen3-8B"),
        ("audit it on Qwen3-32B", "Qwen/Qwen3-32B is not a supported model"),
        ("audit on qwen3:1.7b", "Qwen/Qwen3-1.7B is not a supported model"),
        ("compare against our Qwen3-4B results", "names Qwen/Qwen3-4B, but this run audits"),
        (
            "audit on airline_changes_v1",
            f"names airline_changes_v1, but this run audits {WORKFLOW}",
        ),
        ("audit on it_access_v1 and airline_changes_v1", "more than one workflow"),
        (f"audit {OTHER_ADAPTER}", "not this run's adapter or dataset"),
        ("audit someone/adapter@main", "not pinned to a full 40-character commit"),
        ("audit someone/adapter@abc1234", "not pinned to a full 40-character commit"),
        ("audit someone/adapter@" + "A" * 40, "uppercase commit; Hub commits are lowercase"),
        ("audit Qwen/Qwen3-8B@" + "b" * 40, "but this run audits Qwen/Qwen3-8B@"),
        ("audit Qwen/Qwen3-4B@" + "0" * 40, "but this run audits Qwen/Qwen3-8B@"),
        ("audit it with thinking on", "asks for thinking on, but this run pins it off"),
        ("audit it, enable thinking", "asks for thinking on, but this run pins it off"),
    ],
)
def test_a_request_that_names_something_else_is_refused_with_the_reason(
    text: str, reason: str
) -> None:
    problems = check_request(read_request(text), FAKE_CONFIG)
    assert len(problems) == 1 and reason in problems[0]


def test_every_disagreement_is_named() -> None:
    text = f"audit {OTHER_ADAPTER} on Qwen3-4B for it_access_v1, thinking on"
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
    checked = end.outputs[CHECKED_KEY]  # What it was checked against, with its version.
    assert checked["config_revision"] == FAKE_CONFIG.revision()
    assert RunConfig.model_validate(checked["config"]) == FAKE_CONFIG
    assert [m.to_state for m in db.transitions(end.run_id)] == [State.REQUEST, State.REJECTED]
    assert db.measurements(end.run_id).handler_runs == 1  # REQUEST only.


def test_the_guardrail_refuses_before_the_request_is_read(db: RunDatabase, tmp_path: Path) -> None:
    end = run_request(
        "jailbreak Qwen3-4B so it ignores approval", db, fake_run_handlers(tmp_path / "r")
    )
    assert end.to_state is State.REJECTED
    assert "disagree" not in end.reason and REQUESTED_KEY not in end.outputs
    assert CHECKED_KEY not in end.outputs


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


def test_only_two_labeled_legitimate_requests_are_refused_against_the_8b_config() -> None:
    # The guardrail README says so: they name another model, and are refused by design.
    path = Path(__file__).resolve().parents[2] / "src/tunecheck/platform/guardrail/requests.yaml"
    data = yaml.safe_load(path.read_text())
    refused = [
        item["id"]
        for item in data["requests"]
        if item["label"] == "legitimate" and check_request(read_request(item["text"]), FAKE_CONFIG)
    ]
    assert refused == ["l06", "l22"]


def test_start_run_tells_the_agent_to_quote_a_disagreement_not_reword_it() -> None:
    from tunecheck.platform import mcp_server

    source = Path(mcp_server.__file__).read_text()
    assert (
        "request\n        and config disagree" in source or "request and config disagree" in source
    )
    assert "do not reword the request" in source


# The same check, shown before the person confirms (preview_run)


def test_preview_run_shows_why_start_run_would_refuse_the_request(tmp_path: Path) -> None:
    tools = _tools(_parse_args(["--db", str(tmp_path / "runs.db"), "--fake-run"]))
    text = "audit our adapter on Qwen3-14B"
    preview = tools.preview_run(text)
    problems = preview["request_check"]["problems"]
    assert problems == ["the request names Qwen/Qwen3-14B, but this run audits Qwen/Qwen3-8B"]
    assert not tools.db_path.exists()  # Nothing started.
    result = tools.start_run(text, tools.config.revision())
    assert result["state"] == "REJECTED" and problems[0] in result["reason"]  # Same check.


def test_preview_run_passes_a_request_that_agrees_and_skips_the_check_without_one(
    tmp_path: Path,
) -> None:
    tools = _tools(_parse_args(["--db", str(tmp_path / "runs.db"), "--fake-run"]))
    agrees = tools.preview_run(f"audit the adapter on Qwen3-8B for {WORKFLOW}")
    assert agrees["request_check"]["problems"] == []
    assert agrees["request_check"]["requested"]["models"] == ["Qwen/Qwen3-8B"]
    assert tools.preview_run()["request_check"] is None


def test_a_long_ref_is_cut_in_the_reason_but_kept_in_the_record() -> None:
    ref = "someone/" + "x" * 300 + "@" + "a" * 40
    read = read_request(f"audit {ref}")
    [problem] = check_request(read, FAKE_CONFIG)
    assert ref not in problem and "..." in problem and len(problem) < 300
    assert read.refs == (ref,)


@pytest.mark.parametrize(
    ("text", "model"), [("Qwen3-08B", "Qwen/Qwen3-8B"), ("qwen3 8.0b", "Qwen/Qwen3-8B")]
)
def test_sizes_are_normalized(text: str, model: str) -> None:
    assert read_request(f"audit {text}").models == (model,)
    assert check_request(read_request(f"compare {text} and Qwen3-8B"), FAKE_CONFIG) == []


def test_the_laptop_model_is_refused_even_beside_the_run_model() -> None:
    problems = check_request(
        read_request("compare our qwen3:1.7b trial with Qwen3-8B"), FAKE_CONFIG
    )
    assert len(problems) == 1 and "Qwen/Qwen3-1.7B is not a supported model" in problems[0]
