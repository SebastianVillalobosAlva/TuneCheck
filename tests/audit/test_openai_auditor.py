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
    openai_auditor,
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
    DEFAULT_MAX_OUTPUT_TOKENS,
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_MAX_OUTPUT_TOKENS,
    ENV_MODEL,
    ENV_QUANTIZATION,
    ENV_REVISION,
    ENV_TIMEOUT_S,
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


def _prompt_tokens(
    request: httpx.Request,
) -> int:
    """A prompt size that grows with the conversation, as a real server's does."""
    return len(request.content) // 4


def _as_reply(
    turn: AuditorTurn,
    request: httpx.Request,
) -> httpx.Response:
    """A scripted AuditorTurn as the server would send it, with token counts."""
    calls = [_wire_call(c.call_id, c.name, c.arguments) for c in turn.calls]
    usage = {"prompt_tokens": _prompt_tokens(request), "completion_tokens": 30}
    return _reply(turn.text, calls, usage)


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
        body = json.loads(request.content)
        body["_reported_prompt_tokens"] = _prompt_tokens(request)
        seen.append(body)
        if not turns:
            usage = {"prompt_tokens": _prompt_tokens(request), "completion_tokens": 1}
            return _reply("I have nothing more to do.", None, usage)
        return _as_reply(turns.pop(0), request)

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
    assert body["max_tokens"] == DEFAULT_MAX_OUTPUT_TOKENS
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
    names = (ENV_BASE_URL, ENV_MODEL, ENV_REVISION, ENV_QUANTIZATION, ENV_API_KEY)
    for name in (*names, ENV_TIMEOUT_S, ENV_MAX_OUTPUT_TOKENS):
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
    assert record.output_tokens == 60
    assert record.input_tokens == sum(body["_reported_prompt_tokens"] for body in seen)
    expected = f"gemma-4-e4b@{REVISION}, bf16; auditor prompt v{AUDITOR_PROMPT_VERSION}"
    assert report.audit.auditor_model == expected
    # The second request carries the first turn's calls and their answers.
    roles = [m["role"] for m in seen[1]["messages"]]
    assert roles[-3:] == ["tool", "tool", "user"]
    assert [c["id"] for c in seen[1]["messages"][-4]["tool_calls"]] == ["c1", "c2"]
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
    monkeypatch.setattr(
        openai_auditor,
        "_new_client",
        lambda timeout_s: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(sys, "argv", _argv(run_dir))

    main()

    assert load_audit_run(run_dir).investigated


# ---------------------------------------------------------------- the review round on #142


def test_bad_arguments_are_replayed_as_a_json_object_so_the_next_turn_is_not_refused() -> None:
    # Both servers parse replayed arguments (Reviewers A and B), so the second request must
    # carry a JSON object for every call, whatever the model sent.
    bad = ["{not json", "null", "true", '"cs-010"', "[1, 2]", ""]
    calls = [_wire_call(f"c{i}", "case_scores", raw) for i, raw in enumerate(bad)]
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        usage = {"prompt_tokens": _prompt_tokens(request), "completion_tokens": 5}
        return _reply("", calls if len(sent) == 1 else None, usage)

    model = _model(handler)
    first = model.respond([{"role": "user", "content": "start"}], [])
    history = [
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": c.call_id, "name": c.name, "arguments": c.arguments} for c in first.calls
            ],
        },
    ]
    model.respond(history, [])

    replayed = [c["function"]["arguments"] for c in sent[1]["messages"][1]["tool_calls"]]
    assert all(isinstance(json.loads(raw), dict) for raw in replayed)
    assert first.calls[-1].arguments == {}  # Empty arguments are read as {}.


def test_a_reply_cut_off_at_the_output_limit_stops_the_audit_with_that_reason(
    tmp_path: Path,
) -> None:
    run_dir = _saved_dir(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": '{"overview": "'},
                    "finish_reason": "length",
                }
            ],
            "usage": {"prompt_tokens": _prompt_tokens(request), "completion_tokens": 64},
        }
        return httpx.Response(200, json=body)

    auditor = llm_auditor(
        lambda: _model(handler, max_output_tokens=64), max_steps=5, max_tokens=50_000
    )
    write_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        auditor=auditor,
    )

    record = load_audit_run(run_dir)
    assert not record.investigated and record.steps == 1
    assert record.stop_reason == "the model's reply was cut off at the 64-token output limit"
    assert record.output_tokens == 64  # Usable counts are kept even when the turn is not.


def test_a_context_window_400_becomes_a_fallback_report_not_a_lost_audit(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    error = "This model's maximum context length is 8192 tokens. However, you requested 9100."
    auditor = llm_auditor(
        lambda: _model(lambda r: httpx.Response(400, json={"message": error})),
        max_steps=5,
        max_tokens=50_000,
    )
    write_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        auditor=auditor,
    )

    record = load_audit_run(run_dir)
    assert not record.investigated
    assert record.stop_reason.startswith("the conversation no longer fits the server's context")


def test_a_prompt_that_stops_growing_shows_the_server_cut_the_conversation(
    tmp_path: Path,
) -> None:
    run_dir = _saved_dir(tmp_path)
    calls = [_wire_call("c1", "flag_status", {})]
    auditor = llm_auditor(
        lambda: _model(
            lambda r: _reply("", calls, {"prompt_tokens": 2000, "completion_tokens": 9})
        ),
        max_steps=5,
        max_tokens=50_000,
    )
    write_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        auditor=auditor,
    )

    record = load_audit_run(run_dir)
    assert not record.investigated and record.steps == 2
    assert "no more than the previous turn's 2000" in record.stop_reason


def test_a_server_error_keeps_the_servers_message() -> None:
    with pytest.raises(AuditorServerError, match="CUDA out of memory"):
        _model(lambda r: httpx.Response(500, text="CUDA out of memory")).respond([], [])


def test_a_timeout_raises_a_server_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(AuditorServerError, match="ReadTimeout"):
        _model(handler).respond([], [])


def test_the_timeout_is_applied_to_every_request_even_with_a_given_client() -> None:
    timeouts: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        return _reply("ok", None, {"prompt_tokens": 1, "completion_tokens": 1})

    _model(handler, timeout_s=600).respond([], [])
    assert timeouts == [600.0]


@pytest.mark.parametrize(
    "overrides",
    [
        {"timeout_s": float("nan")},
        {"timeout_s": float("inf")},
        {"base_url": "agents-vm:8000/v1"},
    ],
)
def test_a_timeout_that_is_not_finite_or_a_url_with_no_scheme_is_refused(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        _model(lambda r: _reply(), **overrides)


def test_from_env_reads_the_timeout_and_output_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    required = {
        ENV_BASE_URL: BASE_URL,
        ENV_MODEL: "gemma-4-e4b",
        ENV_REVISION: REVISION,
        ENV_QUANTIZATION: "q4_K_M",
    }
    _set_env(monkeypatch, **required, **{ENV_TIMEOUT_S: "600", ENV_MAX_OUTPUT_TOKENS: "8192"})
    model = auditor_model_from_env()
    assert (model.timeout_s, model.max_output_tokens) == (600.0, 8192)

    _set_env(monkeypatch, **required, **{ENV_TIMEOUT_S: "ten minutes"})
    with pytest.raises(ValueError, match=ENV_TIMEOUT_S):
        auditor_model_from_env()
