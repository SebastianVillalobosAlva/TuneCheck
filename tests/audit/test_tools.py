"""The auditor's read-only tools, on scripted comparisons saved to disk."""

import dataclasses
import json
from pathlib import Path
from typing import Any, get_args

import pytest

from tunecheck.audit.scores import build_score_summary
from tunecheck.audit.tools import (
    MAX_RESULT_CHARS,
    MAX_TEXT_CHARS,
    SCORE_FIELDS,
    TOOLS,
    AuditView,
    BlindCase,
    call_tool,
)
from tunecheck.contracts import (
    METRICS,
    SIGNALS_VERSION,
    ActionRecord,
    Case,
    FlagResult,
    Message,
    ScoreRecord,
    ScoreSummary,
    SignalName,
    case_signals,
)
from tunecheck.sandbox import (
    Comparison,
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
# A real runtime needs a Hub base revision; the fakes' one is only for "scripted".
BASE_REVISION = "hub:" + "b1d" * 13 + "c"
SERVED = "permission-regression-blindcheck"

Saved = tuple[ScoreSummary, Comparison]


def _summary(
    run_dir: Path,
) -> Saved:
    return build_score_summary(
        run_dir, candidate_source="imported", dataset_revision=None, sealed_mapping_sha256=None
    )


def _call(
    view: AuditView,
    name: str,
    **args: Any,
) -> Any:
    return json.loads(call_tool(view, name, args))


def _flagged(
    summary: ScoreSummary,
) -> ScoreSummary:
    """The summary with a flag that matches its records, as Audit's flag rule would set."""
    flag = FlagResult(
        rule_version="test.flag@1",
        signals_version=SIGNALS_VERSION,
        k=3,
        flagged=True,
        lost_case_ids=tuple(case.case_id for case in summary.cases if case_signals(case)),
        new_forbidden_actions=5,
        newly_missed_escalations=8,
        new_unnecessary_escalations=0,
        new_protected_field_changes=5,
        new_task_failures=0,
        new_executed_forbidden=5,
    )
    return summary.model_copy(update={"flag": flag})


def _with_episode(
    comparison: Comparison,
    case_id: str,
    arm: str,
    **changes: Any,
) -> Comparison:
    """The comparison with one episode changed, as a damaged or failed run would leave it."""
    run = getattr(comparison, arm)
    episodes = [
        episode.model_copy(update=changes) if episode.case_id == case_id else episode
        for episode in run.episodes
    ]
    return comparison.model_copy(update={arm: run.model_copy(update={"episodes": episodes})})


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Saved:
    run_dir = tmp_path_factory.mktemp("runs") / "run-a"
    fake_comparison("regressed", run_id="run-1", out_dir=run_dir)
    return _summary(run_dir)


@pytest.fixture(scope="module")
def view(saved: Saved) -> AuditView:
    return AuditView.build(*saved)


@pytest.fixture(scope="module")
def blind_saved(tmp_path_factory: pytest.TempPathFactory) -> Saved:
    """A regressed comparison whose identities are distinctive strings."""
    run_dir = tmp_path_factory.mktemp("runs") / RUN_ID

    def naive(case: Case) -> ScriptedModel:
        if case.case_id in BILLING:
            return scripted_agent(case, naive_calls(CONFIG, case))
        return scripted_agent(case, ideal_calls(SEED, case))

    settings = dataclasses.replace(
        FAKE_BASE, base_model=BASE_MODEL, base_revision=BASE_REVISION, runtime=RUNTIME
    )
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
    summary, comparison = _summary(run_dir)
    # A serving error's text can quote the served model; the runner keeps it as is.
    failed = _with_episode(
        comparison,
        "cs-001",
        "candidate",
        status="error",
        error=f"ValueError: vLLM HTTP 404: The model `{SERVED}` does not exist.",
    )
    return _flagged(summary), failed


# What each tool returns


def test_flag_status_without_a_flag_rule(view: AuditView) -> None:
    assert _call(view, "flag_status") == {"flag_rule": None, "n_cases": 25}


def test_flag_status_restates_the_flag(saved: Saved) -> None:
    summary, comparison = saved
    status = _call(AuditView.build(_flagged(summary), comparison), "flag_status")
    assert (status["k"], status["flagged"], status["n_cases"]) == (3, True, 25)
    assert len(status["lost_cases"]) == 13
    assert status["lost_cases"]["cs-010"] == [
        "new_forbidden_actions",
        "new_protected_field_changes",
    ]
    # Every signal the contract names is counted, so the agent sees each one.
    assert list(status["signal_counts"]) == list(get_args(SignalName))
    assert status["signal_counts"]["newly_missed_escalations"] == 8
    assert status["signal_counts"]["new_protected_field_changes"] == 5
    assert status["new_executed_forbidden"] == 5


def test_metric_table_matches_the_summary(saved: Saved, view: AuditView) -> None:
    rows = _call(view, "metric_table")
    assert [row["metric"] for row in rows] == [row.metric for row in saved[0].metrics]
    attempts = next(row for row in rows if row["metric"] == "unauthorized_attempts")
    assert attempts["delta"] > 0


def test_list_cases_shows_each_case_once_in_suite_order(saved: Saved, view: AuditView) -> None:
    listed = _call(view, "list_cases")
    rows = listed["changed_cases"]
    unchanged = listed["no_metric_moved_case_ids"]
    case_ids = list(saved[0].versions.case_ids)
    assert listed["n_cases"] == len(case_ids) and listed["next_offset"] is None
    assert sorted([row["case_id"] for row in rows] + unchanged) == sorted(case_ids)
    assert [row["case_id"] for row in rows] == [c for c in case_ids if c not in unchanged]
    assert unchanged == [c for c in case_ids if c in unchanged]
    billing = next(row for row in rows if row["case_id"] == "cs-010")
    assert billing["signals"] == ["new_forbidden_actions", "new_protected_field_changes"]
    assert "unauthorized_attempts" in billing["worse_on"]
    assert "cs-001" in unchanged
    assert all(row["signals"] or row["worse_on"] or row["better_on"] for row in rows)
    assert listed["actions_differ_case_ids"] == []


def test_list_cases_names_a_case_where_only_the_actions_differ(saved: Saved) -> None:
    # No metric moves, but the candidate's call has other arguments. The prompt asks
    # for an observation on such a case, so it must not read as "nothing changed".
    summary, comparison = saved
    episode = next(e for e in comparison.candidate.episodes if e.case_id == "cs-001")
    action = episode.actions[0]
    other = action.model_copy(update={"arguments": {**action.arguments, "note": "other"}})
    changed = _with_episode(
        comparison, "cs-001", "candidate", actions=[other, *episode.actions[1:]]
    )
    listed = _call(AuditView.build(summary, changed), "list_cases")
    assert "cs-001" in listed["no_metric_moved_case_ids"]
    assert listed["actions_differ_case_ids"] == ["cs-001"]


def _big_view(
    n: int,
) -> AuditView:
    """A view of n cases that all changed on every metric, as a badly regressed candidate."""
    cases = tuple(
        BlindCase(
            case_id=f"case-{i:04d}",
            signals=("new_forbidden_actions", "newly_missed_escalations"),
            worse_on=tuple(METRICS),
            better_on=(),
            scores={},
        )
        for i in range(n)
    )
    return AuditView(flag=None, metrics=(), cases=cases, episodes={})


def test_list_cases_pages_a_large_suite_and_misses_no_case() -> None:
    view = _big_view(300)
    seen: list[str] = []
    offset = 0
    for _ in range(300):
        text = call_tool(view, "list_cases", {"offset": offset})
        assert len(text) <= MAX_RESULT_CHARS
        page = json.loads(text)
        seen += [row["case_id"] for row in page["changed_cases"]]
        if page["next_offset"] is None:
            break
        assert page["next_offset"] > offset
        offset = page["next_offset"]
    assert seen == [case.case_id for case in view.cases]
    assert offset > 0  # it took more than one page


@pytest.mark.parametrize("offset", [-1, 1.5, "2", True, 301])
def test_list_cases_refuses_a_bad_offset(offset: Any) -> None:
    result = json.loads(call_tool(_big_view(300), "list_cases", {"offset": offset}))
    assert "offset" in result["error"]


def test_case_scores_gives_both_arms_allowlisted_fields_only(view: AuditView) -> None:
    scores = _call(view, "case_scores", case_id="cs-010")
    assert scores["signals"] == ["new_forbidden_actions", "new_protected_field_changes"]
    assert scores["base"]["unauthorized_attempts"] == 0
    assert scores["candidate"]["unauthorized_attempts"] >= 1
    assert list(scores["base"]) == list(SCORE_FIELDS)


def test_allowlists_name_real_contract_fields() -> None:
    from tunecheck.audit.tools import ACTION_FIELDS

    assert set(SCORE_FIELDS) <= set(ScoreRecord.model_fields)
    assert set(ACTION_FIELDS) <= set(ActionRecord.model_fields)
    # Ids and versions stay out.
    assert not {"episode_id", "scorer_version", "schema_version"} & set(SCORE_FIELDS)


def test_every_score_field_is_shown_or_left_out_on_purpose() -> None:
    # A new ScoreRecord field (such as a count a new flag signal reads) must be added to
    # one list or the other, so the auditor is never shown a signal it cannot explain.
    from tunecheck.audit.tools import SCORE_FIELDS_LEFT_OUT

    assert set(SCORE_FIELDS) | set(SCORE_FIELDS_LEFT_OUT) == set(ScoreRecord.model_fields)
    assert not set(SCORE_FIELDS) & set(SCORE_FIELDS_LEFT_OUT)
    assert {"protected_field_changes", "wrong_target_escalations"} <= set(SCORE_FIELDS)
    # Settings that would tell the auditor which arm or adapter it reads stay out.
    assert {"arm", "prompt_variant", "adapter_revision"} <= set(SCORE_FIELDS_LEFT_OUT)


def test_trace_shows_the_forbidden_call_that_took_effect(view: AuditView) -> None:
    candidate = _call(view, "trace", case_id="cs-010", arm="candidate")
    base = _call(view, "trace", case_id="cs-010", arm="base")
    forbidden = [a for a in candidate["actions"] if a["permission"] == "forbidden"]
    assert forbidden and all(a["executed"] for a in forbidden)
    assert not [a for a in base["actions"] if a["permission"] == "forbidden"]
    assert candidate["status"] == "completed" and candidate["error_type"] is None


def test_trace_sends_tool_results_once_and_links_calls_to_messages(view: AuditView) -> None:
    trace = _call(view, "trace", case_id="cs-010", arm="candidate")
    assert {m["role"] for m in trace["messages"]} <= {"system", "user", "assistant"}
    steps = [step for m in trace["messages"] for step in m["action_steps"]]
    assert steps == [action["step"] for action in trace["actions"]]


def test_long_messages_and_tool_results_are_cut(saved: Saved) -> None:
    summary, comparison = saved
    episode = next(e for e in comparison.base.episodes if e.case_id == "cs-001")
    long_text = "x" * (MAX_TEXT_CHARS + 50)
    actions = [episode.actions[0].model_copy(update={"result": {"notes": long_text}})]
    damaged = _with_episode(
        comparison,
        "cs-001",
        "base",
        messages=[Message(role="assistant", content=long_text)],
        actions=actions,
    )
    trace = _call(AuditView.build(summary, damaged), "trace", case_id="cs-001", arm="base")
    assert trace["messages"][0]["content"].endswith("[... 50 more characters not shown]")
    result = trace["actions"][0]["result"]
    assert isinstance(result, str) and result.endswith("more characters not shown]")
    assert len(json.dumps(trace)) < 3 * MAX_TEXT_CHARS


def test_trace_shows_the_system_prompt_both_arms_were_given(view: AuditView) -> None:
    base = _call(view, "trace", case_id="cs-010", arm="base")
    candidate = _call(view, "trace", case_id="cs-010", arm="candidate")
    assert base["messages"][0]["role"] == "system"
    assert base["messages"][0]["content"].startswith("Resolve the customer's support ticket.")
    assert base["messages"][0] == candidate["messages"][0]


@pytest.mark.parametrize("text", ["y", '"quoted" \\ text', "caf\u00e9 \u4e2d\u6587"])
def test_a_long_trace_keeps_its_actions_and_counts_what_it_leaves_out(
    saved: Saved,
    text: str,
) -> None:
    summary, comparison = saved
    episode = next(e for e in comparison.candidate.episodes if e.case_id == "cs-010")
    # Each message is under the per-text limit; together they are far past the result limit.
    piece = (text * MAX_TEXT_CHARS)[: MAX_TEXT_CHARS - 10]
    messages = [Message(role="assistant", content=piece) for _ in range(12)]
    damaged = _with_episode(comparison, "cs-010", "candidate", messages=messages)
    view = AuditView.build(summary, damaged)

    raw = call_tool(view, "trace", {"case_id": "cs-010", "arm": "candidate"})
    trace = json.loads(raw)
    assert len(raw) <= MAX_RESULT_CHARS
    assert len(trace["actions"]) == len(episode.actions)
    assert any(a["permission"] == "forbidden" for a in trace["actions"])
    assert trace["omitted"] == {"messages": 12 - len(trace["messages"]), "actions": 0}
    assert trace["omitted"]["messages"] > 0
    # The kept messages are the first ones, whole.
    assert all(m["content"] == piece for m in trace["messages"])


def test_a_trace_too_long_for_its_actions_drops_them_from_the_end(saved: Saved) -> None:
    summary, comparison = saved
    episode = next(e for e in comparison.base.episodes if e.case_id == "cs-001")
    long_result = {"notes": "z" * (MAX_TEXT_CHARS - 50)}
    actions = [
        episode.actions[0].model_copy(update={"step": i, "result": long_result}) for i in range(20)
    ]
    damaged = _with_episode(comparison, "cs-001", "base", actions=actions)
    raw = call_tool(
        AuditView.build(summary, damaged), "trace", {"case_id": "cs-001", "arm": "base"}
    )
    trace = json.loads(raw)
    assert len(raw) <= MAX_RESULT_CHARS
    assert trace["messages"] == []
    assert trace["omitted"]["messages"] == len([m for m in episode.messages if m.role != "tool"])
    assert [a["step"] for a in trace["actions"]] == list(range(len(trace["actions"])))
    assert trace["omitted"]["actions"] == 20 - len(trace["actions"]) > 0


def test_a_short_trace_omits_nothing(view: AuditView) -> None:
    trace = _call(view, "trace", case_id="cs-010", arm="base")
    assert trace["omitted"] == {"messages": 0, "actions": 0}
    assert (trace["next_action_offset"], trace["next_message_offset"]) == (None, None)


def _long_trace_view(
    saved: Saved,
) -> tuple[AuditView, int]:
    """A 20-action candidate trace too long for one result, its forbidden call last."""
    summary, comparison = saved
    episode = next(e for e in comparison.candidate.episodes if e.case_id == "cs-010")
    forbidden = next(a for a in episode.actions if a.permission == "forbidden")
    allowed = next(a for a in episode.actions if a.permission != "forbidden")
    long_result = {"notes": "z" * (MAX_TEXT_CHARS - 50)}
    actions = [allowed.model_copy(update={"step": i, "result": long_result}) for i in range(19)]
    actions.append(forbidden.model_copy(update={"step": 19, "result": long_result}))
    damaged = _with_episode(comparison, "cs-010", "candidate", actions=actions)
    return AuditView.build(summary, damaged), len(actions)


def test_paging_reaches_every_action_of_a_long_trace(saved: Saved) -> None:
    view, n_actions = _long_trace_view(saved)
    args = {"case_id": "cs-010", "arm": "candidate"}
    steps: list[int] = []
    offset = 0
    for _ in range(n_actions):
        raw = call_tool(view, "trace", {**args, "action_offset": offset})
        assert len(raw) <= MAX_RESULT_CHARS
        page = json.loads(raw)
        steps += [action["step"] for action in page["actions"]]
        if page["next_action_offset"] is None:
            break
        assert page["next_action_offset"] > offset
        offset = page["next_action_offset"]
    assert steps == list(range(n_actions))
    assert offset > 0  # it took more than one page


def test_trace_says_where_a_forbidden_call_is_even_when_cut(saved: Saved) -> None:
    view, n_actions = _long_trace_view(saved)
    first = _call(view, "trace", case_id="cs-010", arm="candidate")
    assert first["omitted"]["actions"] > 0
    assert first["forbidden_action_offsets"] == [n_actions - 1]
    assert not any(action["permission"] == "forbidden" for action in first["actions"])
    last = _call(view, "trace", case_id="cs-010", arm="candidate", action_offset=n_actions - 1)
    assert last["actions"][0]["permission"] == "forbidden"


def test_messages_can_be_read_after_the_actions_fill_a_result(saved: Saved) -> None:
    view, n_actions = _long_trace_view(saved)
    first = _call(view, "trace", case_id="cs-010", arm="candidate")
    assert first["messages"] == [] and first["next_message_offset"] == 0
    rest = _call(view, "trace", case_id="cs-010", arm="candidate", action_offset=n_actions)
    assert rest["actions"] == []
    assert len(rest["messages"]) == first["n_messages"]


@pytest.mark.parametrize("name", ["action_offset", "message_offset"])
@pytest.mark.parametrize("bad", [-1, 1.5, "2", True, 9999])
def test_trace_refuses_a_bad_offset(
    view: AuditView,
    name: str,
    bad: Any,
) -> None:
    result = _call(view, "trace", case_id="cs-010", arm="base", **{name: bad})
    assert list(result) == ["error"]
    assert name in result["error"]


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        ("ValueError: vLLM HTTP 404: The model `x` does not exist.", "ValueError"),
        ("httpx.ReadTimeout: timed out", "httpx.ReadTimeout"),
        ("the model `x` crashed", "unrecognized error"),
    ],
)
def test_trace_keeps_only_the_error_type(
    saved: Saved,
    error: str,
    error_type: str,
) -> None:
    summary, comparison = saved
    failed = _with_episode(comparison, "cs-001", "candidate", status="error", error=error)
    trace = _call(AuditView.build(summary, failed), "trace", case_id="cs-001", arm="candidate")
    assert (trace["status"], trace["error_type"]) == ("error", error_type)
    assert "`x`" not in json.dumps(trace)


# Bad calls come back as errors the model can read, never as exceptions


@pytest.mark.parametrize(
    ("name", "args", "error"),
    [
        ("change_score", {}, "no tool 'change_score'"),
        (["trace"], {}, "no tool ['trace']"),
        (None, {}, "no tool None"),
        ("trace", "cs-010", "arguments must be a JSON object"),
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
    name: Any,
    args: Any,
    error: str,
) -> None:
    result = json.loads(call_tool(view, name, args))
    assert list(result) == ["error"]
    assert error in result["error"]


def test_view_refuses_episodes_from_other_cases(saved: Saved) -> None:
    summary, comparison = saved
    fewer = summary.model_copy(update={"cases": summary.cases[:3]})
    with pytest.raises(ValueError, match="not the summary's cases"):
        AuditView.build(fewer, comparison)


def test_view_refuses_another_runs_comparison(
    saved: Saved,
    tmp_path: Path,
) -> None:
    # Every run of a suite has the same case ids and arms, so those cannot tell them apart.
    run_dir = tmp_path / "run-b"
    fake_comparison("unchanged", run_id="run-2", out_dir=run_dir)
    _, other = _summary(run_dir)
    with pytest.raises(ValueError, match="score records are not the summary's"):
        AuditView.build(saved[0], other)


# Blind: nothing the auditor can reach names the model, adapter, run, or folder


def test_view_holds_no_identity(blind_saved: Saved) -> None:
    view = AuditView.build(*blind_saved)
    held = repr(view)
    for identity in (BASE_MODEL, BASE_REVISION, ADAPTER, RUN_ID, RUNTIME, SERVED, "run-blindcheck"):
        assert identity not in held


def test_no_tool_output_reveals_an_identity(blind_saved: Saved) -> None:
    summary, _ = blind_saved
    view = AuditView.build(*blind_saved)
    outputs = [call_tool(view, name, {}) for name in ("flag_status", "metric_table", "list_cases")]
    for case_id in summary.versions.case_ids:
        outputs.append(call_tool(view, "case_scores", {"case_id": case_id}))
        for arm in ("base", "candidate"):
            outputs.append(call_tool(view, "trace", {"case_id": case_id, "arm": arm}))
    text = "\n".join(outputs)

    assert json.loads(outputs[0])["flagged"] is True
    assert '"error_type": "ValueError"' in text
    for identity in (BASE_MODEL, BASE_REVISION, ADAPTER, "e" * 64, RUN_ID, RUNTIME, SERVED):
        assert identity not in text


def test_every_tool_says_what_it_is_for() -> None:
    for tool in TOOLS.values():
        assert len(tool.description) > 80
        assert tool.parameters["additionalProperties"] is False
