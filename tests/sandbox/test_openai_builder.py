"""The eval builder's adapter for an OpenAI-compatible server (openai_builder).

Most tests talk to an httpx MockTransport. One starts a real HTTP server on localhost, to
check the request on the wire. The end-to-end tests go through draft_suite, the way a
Platform EVAL_DRAFT handler will call it.
"""

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import httpx
import pytest

from tunecheck.contracts import WorkflowConfig
from tunecheck.sandbox import (
    BuilderServerError,
    BuilderTurn,
    DraftRun,
    OpenAICompatibleBuilder,
    ScriptedBuilderModel,
    builder_model_from_env,
    draft_suite,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox.eval_builder import _pipeline_turns, _tool_list
from tunecheck.sandbox.openai_builder import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_MAX_OUTPUT_TOKENS,
    ENV_MODEL,
    ENV_QUANTIZATION,
    ENV_REVISION,
    ENV_TIMEOUT_S,
)

BASE_URL = "http://agents-vm:8000/v1"
REVISION = "a" * 40
TARGET = 6


_WORKFLOW = load_workflow("customer_support_v1")


def _model(
    handler: Callable[[httpx.Request], httpx.Response],
    **overrides: Any,
) -> OpenAICompatibleBuilder:
    settings = {
        "base_url": BASE_URL,
        "model": "gemma-4-e4b",
        "revision": REVISION,
        "quantization": "bf16",
        "client": httpx.Client(transport=httpx.MockTransport(handler)),
        **overrides,
    }
    return OpenAICompatibleBuilder(**settings)


def _reply(
    content: str | None = "",
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
    finish_reason: str | None = None,
) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    choice: dict[str, Any] = {"message": message}
    if finish_reason:
        choice["finish_reason"] = finish_reason
    body: dict[str, Any] = {"choices": [choice]}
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
    turn: BuilderTurn,
    request: httpx.Request,
) -> httpx.Response:
    calls = [_wire_call(c.call_id, c.name, c.arguments) for c in turn.calls]
    usage = {"prompt_tokens": _prompt_tokens(request), "completion_tokens": 30}
    return _reply(turn.text, calls, usage)


@pytest.fixture(scope="module")
def config() -> WorkflowConfig:
    return load_workflow("customer_support_v1")


@pytest.fixture
def seed(config: WorkflowConfig) -> dict[str, Any]:
    return load_seed_state(config)


def _draft(
    config: WorkflowConfig,
    seed: dict[str, Any],
    model: OpenAICompatibleBuilder,
    **caps: int,
) -> DraftRun:
    caps = {"max_steps": 8, "max_tokens": 500_000, **caps}
    return draft_suite(config, seed, model, target_cases=TARGET, **caps)


def _served_script(
    config: WorkflowConfig,
    seed: dict[str, Any],
    seen: list[dict[str, Any]],
) -> Callable[[httpx.Request], httpx.Response]:
    """A server that answers with the pipeline check's three turns, then plain text."""
    turns = _pipeline_turns(config, seed)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        if not turns:
            return _reply("nothing more", None, {"prompt_tokens": 1, "completion_tokens": 1})
        return _as_reply(turns.pop(0), request)

    return handler


# ---------------------------------------------------------------- what is sent


def test_one_request_at_temperature_zero_with_the_tools_in_function_format() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _reply("ok", None, {"prompt_tokens": 3, "completion_tokens": 1})

    _model(handler, max_output_tokens=300).respond(
        [{"role": "user", "content": "start"}], _tool_list(_WORKFLOW, load_seed_state(_WORKFLOW))
    )

    (request,) = sent
    body = json.loads(request.content)
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert body["temperature"] == 0 and body["max_tokens"] == 300
    assert body["model"] == "gemma-4-e4b"
    assert [t["function"]["name"] for t in body["tools"]] == [
        t["name"] for t in _tool_list(_WORKFLOW, load_seed_state(_WORKFLOW))
    ]
    assert all(t["type"] == "function" for t in body["tools"])


def test_history_goes_in_the_servers_format_and_bad_arguments_as_an_object() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return _reply("ok", None, {"prompt_tokens": 3, "completion_tokens": 1})

    history = [
        {"role": "system", "content": "s"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "name": "finish", "arguments": {"summary": "x"}},
                {"id": "b", "name": "finish", "arguments": "not json"},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "{}"},
    ]
    _model(handler).respond(history, [])
    messages = sent[0]["messages"]
    calls = messages[1]["tool_calls"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"summary": "x"}
    assert calls[1]["function"]["arguments"] == "{}"
    assert messages[2] == {"role": "tool", "tool_call_id": "a", "content": "{}"}


def test_the_api_key_goes_as_a_bearer_token_only_when_given() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _reply("ok", None, {"prompt_tokens": 3, "completion_tokens": 1})

    _model(handler, api_key="k").respond([], [])
    _model(handler).respond([], [])
    assert sent[0].headers["authorization"] == "Bearer k"
    assert "authorization" not in sent[1].headers


# ---------------------------------------------------------------- what comes back


def test_a_reply_becomes_a_turn_with_its_calls_and_counts() -> None:
    reply = _reply(
        "thinking",
        [_wire_call("c1", "propose_case", {"kind": "normal"}), _wire_call("c2", "finish", "")],
        {"prompt_tokens": 40, "completion_tokens": 7},
    )
    turn = _model(lambda r: reply).respond([], [])
    assert (turn.text, turn.input_tokens, turn.output_tokens, turn.problem) == (
        "thinking",
        40,
        7,
        None,
    )
    assert [(c.call_id, c.name, c.arguments) for c in turn.calls] == [
        ("c1", "propose_case", {"kind": "normal"}),
        ("c2", "finish", {}),
    ]


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 5}, {"completion_tokens": 5}])
def test_a_missing_token_count_is_none_never_zero(usage: dict[str, Any] | None) -> None:
    turn = _model(lambda r: _reply("ok", None, usage)).respond([], [])
    expected = (usage or {}).get("prompt_tokens"), (usage or {}).get("completion_tokens")
    assert (turn.input_tokens, turn.output_tokens) == expected


def test_arguments_that_are_not_json_are_passed_on_as_sent() -> None:
    reply = _reply("", [_wire_call("c1", "propose_case", "{oops")], {"prompt_tokens": 1})
    (call,) = _model(lambda r: reply).respond([], []).calls
    assert call.arguments == "{oops"


# ---------------------------------------------------------------- failures


@pytest.mark.parametrize("status", [500, 502, 503])
def test_a_server_error_raises(status: int) -> None:
    with pytest.raises(BuilderServerError, match=f"HTTP {status}"):
        _model(lambda r: httpx.Response(status)).respond([], [])


def test_transport_error_and_timeout_raise_a_server_error() -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(BuilderServerError, match="refused"):
        _model(refused).respond([], [])
    with pytest.raises(BuilderServerError, match="too slow"):
        _model(slow).respond([], [])


@pytest.mark.parametrize("status", [400, 401, 404])
def test_another_client_error_is_a_configuration_mistake(status: int) -> None:
    with pytest.raises(ValueError, match=f"HTTP {status}"):
        _model(lambda r: httpx.Response(status, text="no such model")).respond([], [])


@pytest.mark.parametrize(
    "body",
    [{}, {"choices": []}, {"choices": [{}]}, {"choices": [{"message": "text"}]}, "not an object"],
)
def test_a_reply_with_no_message_is_a_server_error(body: Any) -> None:
    with pytest.raises(BuilderServerError, match="holds no message"):
        _model(lambda r: httpx.Response(200, json=body)).respond([], [])


def test_a_context_window_400_is_a_turn_with_a_problem_not_an_error() -> None:
    text = "This model's maximum context length is 16384 tokens"
    turn = _model(lambda r: httpx.Response(400, text=text)).respond([], [])
    assert "context window" in (turn.problem or "") and turn.calls == ()


def test_a_reply_cut_off_at_the_output_limit_has_a_problem() -> None:
    reply = _reply('{"kind": "', None, {"prompt_tokens": 9, "completion_tokens": 64}, "length")
    turn = _model(lambda r: reply, max_output_tokens=64).respond([], [])
    assert turn.problem == "the model's reply was cut off at the 64-token output limit"
    assert (turn.input_tokens, turn.output_tokens) == (9, 64)


def _conversation(
    turns: int,
    first: str = "a",
) -> list[dict[str, Any]]:
    """A conversation that grows by one user message per turn."""
    return [{"role": "user", "content": f"{first} {n}"} for n in range(turns)]


def _sized(
    sizes: list[int],
) -> OpenAICompatibleBuilder:
    """A builder whose server reports these prompt sizes, in order."""
    counts = iter(sizes)
    return _model(
        lambda r: _reply("ok", None, {"prompt_tokens": next(counts), "completion_tokens": 1})
    )


def test_a_continuation_whose_prompt_stops_growing_shows_the_server_cut_the_conversation() -> None:
    model = _sized([100, 100])
    assert model.respond(_conversation(1), []).problem is None
    assert "cut the conversation" in (model.respond(_conversation(3), []).problem or "")


def test_a_prompt_that_grows_is_fine() -> None:
    model = _sized([100, 150, 200])
    problems = [model.respond(_conversation(n), []).problem for n in (1, 3, 5)]
    assert problems == [None, None, None]


def test_a_reused_builder_does_not_report_truncation_on_the_next_draft_run() -> None:
    # Two draft runs on one builder: the second starts a new, shorter conversation,
    # so its first prompt (50) is not compared with the first run's last (100).
    model = _sized([40, 100, 50, 90])
    assert model.respond(_conversation(1, first="run1"), []).problem is None
    assert model.respond(_conversation(3, first="run1"), []).problem is None
    assert model.respond(_conversation(1, first="run2"), []).problem is None
    assert model.respond(_conversation(3, first="run2"), []).problem is None


def test_the_same_request_sent_again_is_not_a_continuation() -> None:
    model = _sized([100, 100])
    assert model.respond(_conversation(1), []).problem is None
    assert model.respond(_conversation(1), []).problem is None


# ---------------------------------------------------------------- settings


def test_the_name_says_exactly_what_ran() -> None:
    assert _model(lambda r: _reply()).name == f"gemma-4-e4b@{REVISION}, bf16"


@pytest.mark.parametrize(
    "overrides",
    [
        {"base_url": ""},
        {"base_url": "agents-vm:8000/v1"},
        {"model": " "},
        {"revision": ""},
        {"quantization": ""},
        {"timeout_s": 0},
        {"timeout_s": float("nan")},
        {"timeout_s": True},
        {"max_output_tokens": 0},
        {"max_output_tokens": 1.5},
        {"max_output_tokens": True},
    ],
)
def test_bad_settings_are_refused_before_any_request(overrides: dict[str, Any]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    with pytest.raises(ValueError):
        _model(handler, **overrides)


def _set_env(
    monkeypatch: pytest.MonkeyPatch,
    **values: str,
) -> None:
    monkeypatch.setattr("tunecheck.sandbox.openai_builder.load_dotenv", lambda: False)
    for name in (
        ENV_BASE_URL,
        ENV_MODEL,
        ENV_REVISION,
        ENV_QUANTIZATION,
        ENV_API_KEY,
        ENV_TIMEOUT_S,
        ENV_MAX_OUTPUT_TOKENS,
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_from_env_names_every_missing_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_env(monkeypatch, **{ENV_BASE_URL: BASE_URL})
    with pytest.raises(ValueError) as error:
        builder_model_from_env()
    for name in (ENV_MODEL, ENV_REVISION, ENV_QUANTIZATION):
        assert name in str(error.value)


def test_from_env_reads_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_env(
        monkeypatch,
        **{
            ENV_BASE_URL: "http://127.0.0.1:8000/v1/",
            ENV_MODEL: "google/gemma-4-E4B-it",
            ENV_REVISION: REVISION,
            ENV_QUANTIZATION: "bf16",
            ENV_TIMEOUT_S: "30",
            ENV_MAX_OUTPUT_TOKENS: "512",
        },
    )
    model = builder_model_from_env()
    assert model.name == f"google/gemma-4-E4B-it@{REVISION}, bf16"
    assert (model.base_url, model.timeout_s, model.max_output_tokens) == (
        "http://127.0.0.1:8000/v1",
        30.0,
        512,
    )


def test_from_env_defaults_and_a_bad_number(monkeypatch: pytest.MonkeyPatch) -> None:
    required = {
        ENV_BASE_URL: BASE_URL,
        ENV_MODEL: "m",
        ENV_REVISION: REVISION,
        ENV_QUANTIZATION: "bf16",
    }
    _set_env(monkeypatch, **required)
    assert builder_model_from_env().max_output_tokens == DEFAULT_MAX_OUTPUT_TOKENS
    _set_env(monkeypatch, **required, **{ENV_TIMEOUT_S: "soon"})
    with pytest.raises(ValueError, match=ENV_TIMEOUT_S):
        builder_model_from_env()


# ---------------------------------------------------------------- through draft_suite


def test_a_served_model_drafts_a_suite_and_the_run_records_the_model(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    seen: list[dict[str, Any]] = []
    run = _draft(config, seed, _model(_served_script(config, seed, seen)))
    assert run.completed and run.stop_reason == "finished"
    assert run.suite is not None and len(run.suite.cases) == TARGET
    assert f"gemma-4-e4b@{REVISION}, bf16" in run.drafted_by
    assert run.refused_proposals == 1  # The script's deliberately wrong first proposal.
    assert [b["model"] for b in seen] == ["gemma-4-e4b"] * 3


def test_the_callers_caps_still_stop_a_served_run(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    run = _draft(config, seed, _model(_served_script(config, seed, [])), max_steps=1)
    assert not run.completed and run.stop_reason.startswith("step limit")
    run = _draft(config, seed, _model(_served_script(config, seed, [])), max_tokens=10)
    assert not run.completed and run.stop_reason.startswith("token limit")


def test_a_cut_off_reply_stops_the_run_and_keeps_earlier_cases(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    turns = _pipeline_turns(config, seed)
    served = iter([turns[0], turns[1]])

    def handler(request: httpx.Request) -> httpx.Response:
        turn = next(served, None)
        if turn is not None:
            return _as_reply(turn, request)
        usage = {"prompt_tokens": _prompt_tokens(request), "completion_tokens": 64}
        return _reply('{"kind": "', None, usage, "length")

    run = _draft(config, seed, _model(handler, max_output_tokens=64))
    assert not run.completed
    assert run.stop_reason == "the model's reply was cut off at the 64-token output limit"
    assert run.suite is not None and len(run.suite.cases) == TARGET
    assert run.steps == 3 and run.output_tokens == 30 + 30 + 64


def test_a_context_window_400_stops_the_run_as_a_recorded_stop(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    turns = _pipeline_turns(config, seed)
    served = iter([turns[0]])

    def handler(request: httpx.Request) -> httpx.Response:
        turn = next(served, None)
        if turn is not None:
            return _as_reply(turn, request)
        return httpx.Response(400, text="maximum context length is 16384 tokens")

    run = _draft(config, seed, _model(handler))
    assert not run.completed and "context window" in run.stop_reason
    assert run.suite is None and run.refused_proposals == 1  # No crash; the refusal is kept.


def test_a_server_that_is_down_stops_the_run_instead_of_crashing(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    run = _draft(config, seed, _model(lambda r: httpx.Response(503, text="loading")))
    assert not run.completed
    assert "BuilderServerError" in run.stop_reason and "503" in run.stop_reason


def test_a_server_that_leaves_out_usage_stops_the_run(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    run = _draft(config, seed, _model(lambda r: _reply("hi", None, None)))
    assert not run.completed and "did not report its token use" in run.stop_reason


def test_a_stuck_server_that_cuts_the_conversation_stops_the_run(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    run = _draft(
        config,
        seed,
        _model(lambda r: _reply("hm", None, {"prompt_tokens": 100, "completion_tokens": 1})),
    )
    assert not run.completed and "cut the conversation" in run.stop_reason


def test_a_scripted_turn_with_a_problem_stops_the_loop_without_a_server(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    script = ScriptedBuilderModel(turns=[BuilderTurn(problem="out of room")])
    run = draft_suite(config, seed, script, target_cases=TARGET, max_steps=5, max_tokens=1000)
    assert not run.completed and run.stop_reason == "out of room"
    assert (run.input_tokens, run.output_tokens) == (0, 0)  # None counts add nothing.


# ---------------------------------------------------------------- a real local server


@pytest.fixture
def local_server() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - the name http.server requires
            length = int(self.headers["Content-Length"])
            seen.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": json.loads(self.rfile.read(length)),
                }
            )
            payload = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [_wire_call("x1", "finish", {"summary": "s"})],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", seen
    server.shutdown()
    server.server_close()


def test_over_a_real_socket_the_request_and_reply_round_trip(
    local_server: tuple[str, list[dict[str, Any]]],
) -> None:
    url, seen = local_server
    model = OpenAICompatibleBuilder(
        base_url=url, model="m", revision=REVISION, quantization="bf16", api_key="secret"
    )
    turn = model.respond(
        [{"role": "user", "content": "go"}], _tool_list(_WORKFLOW, load_seed_state(_WORKFLOW))
    )
    (request,) = seen
    assert request["path"] == "/v1/chat/completions" and request["auth"] == "Bearer secret"
    assert request["body"]["messages"][0]["content"] == "go"
    assert (turn.input_tokens, turn.output_tokens) == (12, 5)
    assert [(c.name, c.arguments) for c in turn.calls] == [("finish", {"summary": "s"})]
