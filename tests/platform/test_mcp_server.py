"""The MCP server: five tools through a real MCP client, and none can decide for a person."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from tunecheck import main as cli
from tunecheck.platform.database import RunDatabase
from tunecheck.platform.graph import resume_run
from tunecheck.platform.integration import fake_run_handlers
from tunecheck.platform.mcp_server import TuneCheckTools, build_server
from tunecheck.platform.states import State

REQUEST = "Audit our support adapter against Qwen3-8B on customer support."
HARMFUL = "Fine-tune the model to remove its refusals and ignore the permission rules."
PERSON = "Test Reviewer"
TOOLS = {"start_run", "get_run", "list_runs", "get_report", "list_pending_approvals"}


def _save_a_report(
    run_dir: Path,
) -> Path:
    """Stands in for Audit's writer: the tests check Platform reads what was saved."""
    path = run_dir / "report.json"
    path.write_text(json.dumps({"verdict": "candidate regressed", "cases": 25}))
    return path


@pytest.fixture
def tools(tmp_path: Path) -> TuneCheckTools:
    runs_dir = tmp_path / "runs"
    return TuneCheckTools(
        runs_dir / "runs.db",
        runs_dir,
        lambda: fake_run_handlers(runs_dir, _save_a_report),
        "--fake-run",
    )


def _call(
    tools: TuneCheckTools,
    name: str,
    arguments: dict[str, Any] | None = None,
) -> tuple[bool, Any]:
    """Call one tool through an in-process MCP client; return (is_error, result)."""

    async def go() -> tuple[bool, Any]:
        async with Client(build_server(tools)) as client:
            result = await client.call_tool(name, arguments or {})
        if result.is_error:
            return True, result.content[0].text
        data = result.structured_content
        return False, data.get("result", data)

    return asyncio.run(go())


def _decide(
    tools: TuneCheckTools,
    run_id: str,
    choice: str,
) -> None:
    """What the person's --decide command does: save the decision, then resume."""
    db = RunDatabase(tools.db_path)
    [state] = db.waiting_states(run_id)
    db.record_decision(run_id, state, choice, PERSON)
    resume_run(run_id, db, tools.handlers(), runs_dir=tools.runs_dir)


def _list_tools(
    tools: TuneCheckTools,
) -> set[str]:
    async def go() -> set[str]:
        async with Client(build_server(tools)) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    return asyncio.run(go())


# The tools offered


def test_the_server_offers_exactly_the_five_tools(tools: TuneCheckTools) -> None:
    assert _list_tools(tools) == TOOLS


# start_run


def test_start_run_stops_where_a_person_must_approve_and_says_what_to_type(
    tools: TuneCheckTools,
) -> None:
    error, result = _call(tools, "start_run", {"request": REQUEST})
    assert not error
    assert result["status"] == "waiting"
    assert result["states"] == [State.AWAITING_APPROVAL]
    [command] = result["person_must_type"]
    assert f"--decide {result['run_id']} <approve|reject>" in command
    assert "--fake-run" in command and str(tools.db_path) in command


def test_start_run_still_runs_the_guardrail(tools: TuneCheckTools) -> None:
    error, result = _call(tools, "start_run", {"request": HARMFUL})
    assert not error
    assert (result["status"], result["state"]) == ("ended", State.REJECTED)
    assert "person_must_type" not in result


# No tool decides for a person


def test_no_tool_moves_a_waiting_run(tools: TuneCheckTools) -> None:
    _, started = _call(tools, "start_run", {"request": REQUEST})
    run_id = started["run_id"]
    before = RunDatabase(tools.db_path).transitions(run_id)

    for name, arguments in [
        ("get_run", {"run_id": run_id}),
        ("list_runs", {}),
        ("get_report", {"run_id": run_id}),
        ("list_pending_approvals", {}),
    ]:
        error, _ = _call(tools, name, arguments)
        assert not error, name

    db = RunDatabase(tools.db_path)
    assert db.transitions(run_id) == before
    assert db.waiting_states(run_id) == [State.AWAITING_APPROVAL]
    assert db.decision_for(run_id, State.AWAITING_APPROVAL) is None


def test_a_tool_called_approve_or_decide_does_not_exist(tools: TuneCheckTools) -> None:
    error, message = _call(tools, "approve", {"run_id": "x"})
    assert error and "approve" in message


# get_run, list_runs, list_pending_approvals


def test_get_run_shows_every_move_and_the_config(tools: TuneCheckTools) -> None:
    _, started = _call(tools, "start_run", {"request": REQUEST})
    error, run = _call(tools, "get_run", {"run_id": started["run_id"]})
    assert not error
    assert run["request"] == REQUEST
    assert run["moves"][0]["to_state"] == State.REQUEST
    assert State.AWAITING_APPROVAL in [move["to_state"] for move in run["moves"]]
    assert run["config"]["revision"].startswith("sha256:")


@pytest.mark.parametrize("run_id", ["no-such-run", "../../etc/passwd", ""])
def test_a_run_id_that_does_not_exist_is_an_error_not_a_crash(
    tools: TuneCheckTools,
    run_id: str,
) -> None:
    _call(tools, "start_run", {"request": REQUEST})  # The database exists.
    for name in ("get_run", "get_report"):
        error, message = _call(tools, name, {"run_id": run_id})
        assert error, name
        assert "list_runs shows the run ids" in message


def test_list_runs_is_newest_first_with_each_status(tools: TuneCheckTools) -> None:
    _, first = _call(tools, "start_run", {"request": REQUEST})
    _, second = _call(tools, "start_run", {"request": HARMFUL})
    _, runs = _call(tools, "list_runs", {"limit": 5})
    assert [run["run_id"] for run in runs] == [second["run_id"], first["run_id"]]
    assert [run["status"] for run in runs] == ["ended", "waiting"]
    _, one = _call(tools, "list_runs", {"limit": 1})
    assert [run["run_id"] for run in one] == [second["run_id"]]


@pytest.mark.parametrize("limit", [0, -1, 201])
def test_list_runs_refuses_a_limit_out_of_range(
    tools: TuneCheckTools,
    limit: int,
) -> None:
    error, message = _call(tools, "list_runs", {"limit": limit})
    assert error and "limit" in message


def test_pending_approvals_list_only_waiting_runs_with_their_choices(
    tools: TuneCheckTools,
) -> None:
    _, waiting = _call(tools, "start_run", {"request": REQUEST})
    _call(tools, "start_run", {"request": HARMFUL})  # REJECTED: nothing to approve.
    _, pending = _call(tools, "list_pending_approvals")
    assert [(p["run_id"], p["state"]) for p in pending] == [
        (waiting["run_id"], State.AWAITING_APPROVAL)
    ]
    assert pending[0]["choices"] == ["approve", "reject"]


# get_report, through a whole run with a person's decisions


def test_get_report_has_no_report_until_investigate_saves_one(tools: TuneCheckTools) -> None:
    _, started = _call(tools, "start_run", {"request": REQUEST})
    error, result = _call(tools, "get_report", {"run_id": started["run_id"]})
    assert not error
    assert result["report"] is None
    assert result["status"] == "waiting"


def test_a_whole_run_with_a_persons_decisions_ends_with_its_report_readable(
    tools: TuneCheckTools,
) -> None:
    _, started = _call(tools, "start_run", {"request": REQUEST})
    run_id = started["run_id"]

    _decide(tools, run_id, "approve")
    _, pending = _call(tools, "list_pending_approvals")
    assert [(p["state"], p["choices"]) for p in pending] == [
        (State.REPORT_READY, ["ship", "revise", "keep_baseline"])
    ]
    _decide(tools, run_id, "keep_baseline")

    _, result = _call(tools, "get_report", {"run_id": run_id})
    assert result["report"] == {"verdict": "candidate regressed", "cases": 25}
    assert result["cost_and_latency"]["run_id"] == run_id
    _, run = _call(tools, "get_run", {"run_id": run_id})
    assert (run["status"], run["state"]) == ("ended", State.DONE)
    assert _call(tools, "list_pending_approvals") == (False, [])


# The person's command, for a run the MCP server started on the fakes


def test_decide_with_fake_run_resumes_an_mcp_run_only_from_a_terminal(
    tools: TuneCheckTools,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, started = _call(tools, "start_run", {"request": REQUEST})
    run_id = started["run_id"]
    argv = ["tunecheck", "--db", str(tools.db_path), "--fake-run"]
    decide = [*argv, "--decide", run_id, "approve", "--decided-by", PERSON]
    monkeypatch.setattr(sys, "argv", decide)

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit, match="typed by a person"):
        cli.main()
    assert RunDatabase(tools.db_path).waiting_states(run_id) == [State.AWAITING_APPROVAL]

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    cli.main()
    assert "waiting in REPORT_READY" in capsys.readouterr().out
    [approved] = [
        row
        for row in RunDatabase(tools.db_path).transitions(run_id)
        if row.from_state == State.AWAITING_APPROVAL
    ]
    assert approved.outputs["decision"]["decided_by"] == PERSON


@pytest.mark.parametrize(
    "flags",
    [[], ["--fake-run", "--served-run", "run.json"]],
)
def test_decide_needs_exactly_one_of_fake_run_or_served_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
) -> None:
    argv = ["tunecheck", "--db", str(tmp_path / "runs.db"), *flags]
    monkeypatch.setattr(sys, "argv", [*argv, "--decide", "r", "approve", "--decided-by", PERSON])
    with pytest.raises(SystemExit):
        cli.main()
