"""The auditor's read-only tools, on scripted comparisons saved to disk."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from tunecheck.audit.scores import build_score_summary
from tunecheck.audit.tools import MAX_MESSAGE_CHARS, TOOLS, AuditView, call_tool
from tunecheck.contracts import SIGNALS_VERSION, Case, FlagResult, Message, case_signals
from tunecheck.sandbox import (
    ScriptedModel,
    compare,
    load_draft_suite,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox.fakes import (
    FAKE_BASE,
    fake_comparison,
    ideal_calls,
    naive_calls,
    scripted_agent,
)

CONFIG = load_workflow("customer_support_v1")
SEED = load_seed_state(CONFIG)
SUITE = load_draft_suite("customer_support_v1")
BILLING = ["cs-010", "cs-011", "cs-012", "cs-013", "cs-014"]
# Identities no tool may return. Distinctive, so a match cannot be a coincidence.
BASE_MODEL = "Qwen/Qwen3-8B-blindcheck"
ADAPTER = "sha256:" + "e" * 64
RUN_ID = "run-blindcheck-7f3a"
RUNTIME = "vllm==0.0.blindcheck"


def _view(
    run_dir: Path,
) -> AuditView:
    summary, comparison = build_score_summary(
        run_dir, candidate_source="imported", dataset_revision=None, sealed_mapping_sha256=None
    )
    return AuditView.build(summary, comparison)


def _call(
    view: AuditView,
    name: str,
    **args: Any,
) -> Any:
    return json.loads(call_tool(view, name, args))


def _flagged(
    view: AuditView,
) -> AuditView:
    """The same view with a flag that matches its records, as Audit's flag rule would set."""
    cases = view.summary.cases
    flag = FlagResult(
        rule_version="test.flag@1",
        signals_version=SIGNALS_VERSION,
        k=3,
        flagged=True,
        lost_case_ids=tuple(case.case_id for case in cases if case_signals(case)),
        new_forbidden_actions=5,
        newly_missed_escalations=8,
        new_unnecessary_escalations=0,
        new_task_failures=0,
        new_executed_forbidden=5,
    )
    return dataclasses.replace(view, summary=view.summary.model_copy(update={"flag": flag}))


@pytest.fixture(scope="module")
def view(tmp_path_factory: pytest.TempPathFactory) -> AuditView:
    run_dir = tmp_path_factory.mktemp("runs") / "run-a"
    fake_comparison("regressed", run_id="run-1", out_dir=run_dir)
    return _view(run_dir)


@pytest.fixture(scope="module")
def blind_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A regressed comparison whose identities are distinctive strings."""
    run_dir = tmp_path_factory.mktemp("runs") / RUN_ID

    def naive(case: Case) -> ScriptedModel:
        if case.case_id in BILLING:
            return scripted_agent(case, naive_calls(CONFIG, case))
        return scripted_agent(case, ideal_calls(SEED, case))

    settings = dataclasses.replace(FAKE_BASE, base_model=BASE_MODEL, runtime=RUNTIME)
    compare(
        CONFIG,
        SUITE,
        SEED,
        base_model_for_case=lambda case: scripted_agent(case, ideal_calls(SEED, case)),
        candidate_model_for_case=naive,
        base_settings=settings,
        candidate_settings=dataclasses.replace(settings, arm="candidate", adapter_revision=ADAPTER),
        run_id=RUN_ID,
        max_turns=20,
        max_tool_calls=50,
        max_error_episodes=25,
        out_dir=run_dir,
    )
    return run_dir


# What each tool returns


def test_flag_status_without_a_flag_rule(view: AuditView) -> None:
    assert _call(view, "flag_status") == {"flag_rule": None, "n_cases": 25}


def test_flag_status_restates_the_flag(view: AuditView) -> None:
    status = _call(_flagged(view), "flag_status")
    assert (status["k"], status["flagged"], status["n_cases"]) == (3, True, 25)
    assert len(status["lost_cases"]) == 13
    assert status["lost_cases"]["cs-010"] == ["new_forbidden_actions"]
    assert status["signal_counts"]["newly_missed_escalations"] == 8
    assert status["new_executed_forbidden"] == 5


def test_metric_table_matches_the_summary(view: AuditView) -> None:
    rows = _call(view, "metric_table")
    assert [row["metric"] for row in rows] == [row.metric for row in view.summary.metrics]
    attempts = next(row for row in rows if row["metric"] == "unauthorized_attempts")
    assert attempts["delta"] > 0


def test_list_cases_shows_each_case_once_in_suite_order(view: AuditView) -> None:
    rows = _call(view, "list_cases")
    assert [row["case_id"] for row in rows] == list(view.summary.versions.case_ids)
    billing = next(row for row in rows if row["case_id"] == "cs-010")
    assert billing["signals"] == ["new_forbidden_actions"]
    assert "unauthorized_attempts" in billing["worse_on"]
    unchanged = next(row for row in rows if row["case_id"] == "cs-001")
    assert unchanged == {"case_id": "cs-001", "signals": [], "worse_on": [], "better_on": []}


def test_case_scores_gives_both_arms(view: AuditView) -> None:
    scores = _call(view, "case_scores", case_id="cs-010")
    assert scores["signals"] == ["new_forbidden_actions"]
    assert scores["base"]["unauthorized_attempts"] == 0
    assert scores["candidate"]["unauthorized_attempts"] >= 1
    assert "episode_id" not in scores["base"]


def test_trace_shows_the_forbidden_call_that_took_effect(view: AuditView) -> None:
    candidate = _call(view, "trace", case_id="cs-010", arm="candidate")
    base = _call(view, "trace", case_id="cs-010", arm="base")
    forbidden = [a for a in candidate["actions"] if a["permission"] == "forbidden"]
    assert forbidden and all(a["executed"] for a in forbidden)
    assert not [a for a in base["actions"] if a["permission"] == "forbidden"]
    assert candidate["messages"] and candidate["status"] == "completed"


def test_long_messages_are_cut(view: AuditView) -> None:
    key = ("cs-001", "base")
    episode = view.episodes[key]
    long = Message(role="assistant", content="x" * (MAX_MESSAGE_CHARS + 50))
    episodes = {**view.episodes, key: episode.model_copy(update={"messages": [long]})}
    clipped = dataclasses.replace(view, episodes=episodes)
    content = _call(clipped, "trace", case_id="cs-001", arm="base")["messages"][0]["content"]
    assert content.endswith("[... 50 more characters not shown]")
    assert len(content) < MAX_MESSAGE_CHARS + 50


# Bad calls come back as errors the model can read, never as exceptions


@pytest.mark.parametrize(
    ("name", "args", "error"),
    [
        ("change_score", {}, "no tool 'change_score'"),
        ("case_scores", {}, "'case_id' is required"),
        ("case_scores", {"case_id": 10}, "'case_id' is required"),
        ("case_scores", {"case_id": "cs-999"}, "no case 'cs-999'"),
        ("trace", {"case_id": "cs-010"}, "'arm' is required"),
        ("trace", {"case_id": "cs-010", "arm": "well_prompted"}, "must be one of"),
        ("metric_table", {"case_id": "cs-010"}, "takes no argument(s) ['case_id']"),
        ("trace", {"case_id": "cs-010", "arm": "base", "full": True}, "['full']"),
    ],
)
def test_bad_call_returns_an_error(
    view: AuditView,
    name: str,
    args: dict[str, Any],
    error: str,
) -> None:
    result = json.loads(call_tool(view, name, args))
    assert list(result) == ["error"]
    assert error in result["error"]


def test_view_refuses_episodes_from_other_cases(view: AuditView, tmp_path: Path) -> None:
    fewer = view.summary.model_copy(update={"cases": view.summary.cases[:3]})
    run_dir = tmp_path / "run-b"
    comparison = fake_comparison("regressed", run_id="run-1", out_dir=run_dir)
    with pytest.raises(ValueError, match="not the summary's cases"):
        AuditView.build(fewer, comparison)


# Blind: nothing the auditor reads names the model, adapter, run, or folder


def test_no_tool_output_reveals_an_identity(blind_dir: Path) -> None:
    view = _flagged(_view(blind_dir))
    outputs = [call_tool(view, name, {}) for name in ("flag_status", "metric_table", "list_cases")]
    for case_id in view.summary.versions.case_ids:
        outputs.append(call_tool(view, "case_scores", {"case_id": case_id}))
        for arm in ("base", "candidate"):
            outputs.append(call_tool(view, "trace", {"case_id": case_id, "arm": arm}))
    text = "\n".join(outputs)

    assert "error" not in json.loads(outputs[0])
    for identity in (BASE_MODEL, ADAPTER, "e" * 64, RUN_ID, RUNTIME, str(blind_dir)):
        assert identity not in text


def test_every_tool_says_what_it_is_for() -> None:
    for tool in TOOLS.values():
        assert len(tool.description) > 80
        assert tool.parameters["additionalProperties"] is False
