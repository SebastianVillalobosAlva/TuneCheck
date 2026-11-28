"""The auditor's adapter for an OpenAI-compatible server (tunecheck.audit.openai_auditor).

No real server: every test talks to an httpx MockTransport. Each rule has a side that
passes and a side that fails, and the end-to-end tests go through write_report and
load_audit_run, the way Platform and eval 3 will call it.
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from tunecheck.audit import (
    llm_auditor,
    load_audit_run,
    load_report,
    write_report,
)
from tunecheck.audit.__main__ import main
from tunecheck.audit.auditor import (
    AUDITOR_PROMPT_VERSION,
    SUBMIT_TOOL,
    AuditorTurn,
    _pipeline_model,
    _tool_list,
)
from tunecheck.audit.openai_auditor import (
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_MODEL,
    ENV_QUANTIZATION,
    ENV_REVISION,
    AuditorServerError,
    OpenAICompatibleAuditor,
    auditor_model_from_env,
)
from tunecheck.audit.scores import build_score_summary
from tunecheck.sandbox.fakes import fake_comparison

BASE_URL = "http://agents-vm:8000/v1"
REVISION = "a" * 40


def _model(
    handler: Callable[[httpx.Request], httpx.Response],
    **overrides: Any,
) -> OpenAICompatibleAuditor:
    settings = {
        "base_url": BASE_URL,
        "model": "gemma-4-e4b",
        "revision": REVISION,
        "quantization": "bf16",
        "client": httpx.Client(transport=httpx.MockTransport(handler)),
        **overrides,
    }
    return OpenAICompatibleAuditor(**settings)


def _reply(
    content: str | None = "",
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    body: dict[str, Any] = {"choices": [{"message": message}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _wire_call(
    call_id: str,
    name: str,
    arguments: Any,
) -> dict[str, Any]:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}


def _as_reply(
    turn: AuditorTurn,
) -> httpx.Response:
    """A scripted AuditorTurn as the server would send it, with token counts."""
    calls = [_wire_call(c.call_id, c.name, c.arguments) for c in turn.calls]
    return _reply(turn.text, calls, {"prompt_tokens": 120, "completion_tokens": 30})


def _saved_dir(
    tmp_path: Path,
) -> Path:
    run_dir = tmp_path / "run-a"
    fake_comparison("regressed", run_id="run-1", out_dir=run_dir)
    return run_dir


def _scripted_server(
    run_dir: Path,
    seen: list[dict[str, Any]],
) -> Callable[[httpx.Request], httpx.Response]:
    """A server that answers with the pipeline check's two turns, then plain text."""
    summary, _ = build_score_summary(
        run_dir, candidate_source="imported", dataset_revision=None, sealed_mapping_sha256=None
    )
    turns = list(_pipeline_model(summary).turns)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        if not turns:
            return _reply(
                "I have nothing more to do.", None, {"prompt_tokens": 1, "completion_tokens": 1}
            )
        return _as_reply(turns.pop(0))

    return handler


# ---------------------------------------------------------------- what is sent


def test_one_request_at_temperature_zero_with_the_tools_in_function_format() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _reply("ok", None, {"prompt_tokens": 3, "completion_tokens": 1})

    tools = _tool_list()
    _model(handler).respond([{"role": "user", "content": "start"}], tools)

    (request,) = sent
    body = json.loads(request.content)
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert body["model"] == "gemma-4-e4b" and body["temperature"] == 0
    assert body["max_tokens"] >= 1
    assert [t["function"]["name"] for t in body["tools"]] == [t["name"] for t in tools]
    assert all(t["type"] == "function" for t in body["tools"])
    assert "Authorization" not in request.headers


def test_history_is_sent_in_the_servers_format() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return _reply("ok", None, {"prompt_tokens": 3, "completion_tokens": 1})

    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "name": "case_scores", "arguments": {"case_id": "cs-010"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
    ]
    _model(handler).respond(messages, [])

    wire = sent[0]["messages"]
    assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool"]
    (call,) = wire[2]["tool_calls"]
    assert call == _wire_call("c1", "case_scores", {"case_id": "cs-010"})
    assert wire[3] == {"role": "tool", "tool_call_id": "c1", "content": "{}"}


def test_the_api_key_goes_as_a_bearer_token_when_given() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _reply("ok", None, {"prompt_tokens": 1, "completion_tokens": 1})

    _model(handler, api_key="secret").respond([{"role": "user", "content": "x"}], [])
    assert sent[0].headers["Authorization"] == "Bearer secret"


# ---------------------------------------------------------------- what is read back


def test_a_reply_becomes_a_turn_with_its_calls_and_counts() -> None:
    calls = [
        _wire_call("c1", "flag_status", {}),
        _wire_call("c2", "case_scores", {"case_id": "cs-1"}),
    ]
    turn = _model(
        lambda r: _reply(None, calls, {"prompt_tokens": 50, "completion_tokens": 7})
    ).respond([], [])

    assert turn.text == ""
    assert [(c.call_id, c.name, c.arguments) for c in turn.calls] == [
        ("c1", "flag_status", {}),
        ("c2", "case_scores", {"case_id": "cs-1"}),
    ]
    assert (turn.input_tokens, turn.output_tokens) == (50, 7)


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 5}, {"completion_tokens": 5}])
def test_a_missing_token_count_is_none_never_zero(usage: dict[str, Any] | None) -> None:
    turn = _model(lambda r: _reply("hi", None, usage)).respond([], [])
    assert None in (turn.input_tokens, turn.output_tokens)


def test_arguments_that_are_not_json_are_passed_on_as_sent() -> None:
    calls = [_wire_call("c1", "case_scores", "{not json")]
    turn = _model(
        lambda r: _reply("", calls, {"prompt_tokens": 1, "completion_tokens": 1})
    ).respond([], [])
    assert turn.calls[0].arguments == "{not json"


# ---------------------------------------------------------------- failures


@pytest.mark.parametrize("status", [500, 502, 503])
def test_a_server_error_raises_and_stops_the_audit(status: int) -> None:
    with pytest.raises(AuditorServerError, match=f"HTTP {status}"):
        _model(lambda r: httpx.Response(status)).respond([], [])


def test_a_transport_error_raises_a_server_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(AuditorServerError, match="refused"):
        _model(handler).respond([], [])


@pytest.mark.parametrize("status", [400, 401, 404])
def test_a_client_error_is_a_configuration_mistake(status: int) -> None:
    with pytest.raises(ValueError, match=f"HTTP {status}"):
        _model(lambda r: httpx.Response(status, text="no such model")).respond([], [])


@pytest.mark.parametrize(
    "body",
    [{}, {"choices": []}, {"choices": [{}]}, {"choices": [{"message": "text"}]}, "not an object"],
)
def test_a_reply_with_no_message_is_a_server_error(body: Any) -> None:
    with pytest.raises(AuditorServerError, match="holds no message"):
        _model(lambda r: httpx.Response(200, json=body)).respond([], [])


def test_a_reply_that_is_not_json_is_a_server_error() -> None:
    with pytest.raises(AuditorServerError, match="holds no message"):
        _model(lambda r: httpx.Response(200, text="<html>")).respond([], [])


# ---------------------------------------------------------------- its name


def test_the_name_says_exactly_what_ran() -> None:
    model = _model(lambda r: _reply(), quantization="q4_K_M")
    assert model.name == f"gemma-4-e4b@{REVISION}, q4_K_M"


@pytest.mark.parametrize(
    "overrides",
    [
        {"revision": ""},
        {"quantization": "  "},
        {"model": ""},
        {"base_url": ""},
        {"revision": None},
        {"timeout_s": 0},
        {"timeout_s": True},
        {"max_output_tokens": 0},
        {"max_output_tokens": 2.5},
    ],
)
def test_bad_settings_are_refused_before_any_request(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _model(lambda r: _reply(), **overrides)


# ---------------------------------------------------------------- from the environment


def _set_env(
    monkeypatch: pytest.MonkeyPatch,
    **values: str | None,
) -> None:
    monkeypatch.setattr("tunecheck.audit.openai_auditor.load_dotenv", lambda: False)
    for name in (ENV_BASE_URL, ENV_MODEL, ENV_REVISION, ENV_QUANTIZATION, ENV_API_KEY):
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        if value is not None:
            monkeypatch.setenv(name, value)


def test_from_env_names_every_missing_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_env(monkeypatch, **{ENV_BASE_URL: BASE_URL, ENV_MODEL: "gemma-4-e4b"})
    with pytest.raises(ValueError) as error:
        auditor_model_from_env()
    assert ENV_REVISION in str(error.value) and ENV_QUANTIZATION in str(error.value)
    assert ENV_BASE_URL not in str(error.value).split("optional")[0]


def test_from_env_builds_the_named_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_env(
        monkeypatch,
        **{
            ENV_BASE_URL: BASE_URL,
            ENV_MODEL: "phi-4-mini",
            ENV_REVISION: REVISION,
            ENV_QUANTIZATION: "bf16",
        },
    )
    assert auditor_model_from_env().name == f"phi-4-mini@{REVISION}, bf16"


# ---------------------------------------------------------------- end to end


def test_a_served_model_audit_is_saved_as_investigated(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    seen: list[dict[str, Any]] = []
    handler = _scripted_server(run_dir, seen)
    auditor = llm_auditor(lambda: _model(handler), max_steps=5, max_tokens=10_000)

    write_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        auditor=auditor,
    )

    record = load_audit_run(run_dir)
    report = load_report(run_dir)
    assert record.auditor == "model" and record.completed and record.investigated
    assert record.steps == 2 and len(seen) == 2
    assert (record.input_tokens, record.output_tokens) == (240, 60)
    expected = f"gemma-4-e4b@{REVISION}, bf16; auditor prompt v{AUDITOR_PROMPT_VERSION}"
    assert report.audit.auditor_model == expected
    # The second request carries the first turn's calls and their answers.
    roles = [m["role"] for m in seen[1]["messages"]]
    assert roles.count("tool") == 2 and seen[1]["messages"][-1]["role"] in {"tool", "user"}
    assert any(t["function"]["name"] == SUBMIT_TOOL for t in seen[0]["tools"])


def test_a_server_that_leaves_out_usage_gets_a_fallback_report(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    calls = [_wire_call("c1", "flag_status", {})]
    auditor = llm_auditor(
        lambda: _model(lambda r: _reply("", calls, None)), max_steps=5, max_tokens=10_000
    )

    write_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        auditor=auditor,
    )

    record = load_audit_run(run_dir)
    assert not record.completed and not record.investigated
    assert "did not report its token use" in record.stop_reason


def test_a_server_failure_saves_no_report(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    auditor = llm_auditor(
        lambda: _model(lambda r: httpx.Response(503)), max_steps=5, max_tokens=10_000
    )

    with pytest.raises(AuditorServerError):
        write_report(
            run_dir,
            candidate_source="imported",
            dataset_revision=None,
            sealed_mapping_sha256=None,
            auditor=auditor,
        )
    assert not (run_dir / "report.json").exists()
    assert not (run_dir / "audit-run.json").exists()


# ---------------------------------------------------------------- the command line


def _argv(run_dir: Path) -> list[str]:
    return [
        "tunecheck.audit",
        "--run",
        str(run_dir),
        "--candidate-source",
        "imported",
        "--auditor",
        "model",
        "--max-steps",
        "5",
        "--max-tokens",
        "10000",
    ]


def test_the_command_line_refuses_a_missing_setting_before_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = _saved_dir(tmp_path)
    _set_env(monkeypatch, **{ENV_BASE_URL: BASE_URL})
    monkeypatch.setattr(sys, "argv", _argv(run_dir))

    with pytest.raises(SystemExit):
        main()
    assert ENV_REVISION in capsys.readouterr().err
    assert not (run_dir / "report.json").exists()


def test_the_command_line_runs_the_served_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _saved_dir(tmp_path)
    handler = _scripted_server(run_dir, [])
    _set_env(
        monkeypatch,
        **{
            ENV_BASE_URL: BASE_URL,
            ENV_MODEL: "gemma-4-e4b",
            ENV_REVISION: REVISION,
            ENV_QUANTIZATION: "bf16",
        },
    )
    real_client = httpx.Client
    monkeypatch.setattr(
        "tunecheck.audit.openai_auditor.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(sys, "argv", _argv(run_dir))

    main()

    assert load_audit_run(run_dir).investigated
