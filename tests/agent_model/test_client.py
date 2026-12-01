"""The shared client for the agents' self-hosted model (decision 0009).

Both sides of each rule, called the way a section's wrapper calls it, plus one check that
the auditor's and the builder's wrappers behave the same on the same server.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from tunecheck.agent_model import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    ModelCall,
    ModelServerError,
    ModelTurn,
    OpenAIChatClient,
    chat_client_from_env,
    env_name,
    settings_from_env,
)
from tunecheck.audit.openai_auditor import AuditorServerError, OpenAICompatibleAuditor
from tunecheck.sandbox.openai_builder import BuilderServerError, OpenAICompatibleBuilder

BASE_URL = "http://agents-vm:8000/v1"
REVISION = "a" * 40
TOOL = {"name": "lookup", "description": "Look a thing up.", "parameters": {"type": "object"}}


def _client(
    handler: Callable[[httpx.Request], httpx.Response],
    cls: type[OpenAIChatClient] = OpenAIChatClient,
    **overrides: Any,
) -> OpenAIChatClient:
    settings = {
        "base_url": BASE_URL,
        "model": "gemma-4-e4b",
        "revision": REVISION,
        "quantization": "bf16",
        "client": httpx.Client(transport=httpx.MockTransport(handler)),
        **overrides,
    }
    return cls(**settings)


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


def _usage(
    prompt: int = 10,
) -> dict[str, int]:
    return {"prompt_tokens": prompt, "completion_tokens": 5}


# ---------------------------------------------------------------- what is sent


def test_one_request_at_temperature_zero_with_the_tools_in_function_format() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _reply("hi", None, _usage())

    _client(handler, max_output_tokens=300).chat([{"role": "user", "content": "q"}], [TOOL])
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == f"{BASE_URL}/chat/completions"
    assert (body["model"], body["temperature"], body["max_tokens"]) == ("gemma-4-e4b", 0, 300)
    assert body["tools"] == [{"type": "function", "function": {**TOOL}}]
    assert "authorization" not in seen[0].headers


def test_the_api_key_goes_as_a_bearer_token_only_when_given() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _reply("", None, _usage())

    _client(handler, api_key="secret").chat([], [])
    _client(handler).chat([], [])
    assert seen[0].headers["authorization"] == "Bearer secret"
    assert "authorization" not in seen[1].headers


def test_history_replays_calls_with_arguments_that_are_always_a_json_object() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _reply("", None, _usage())

    history = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "name": "lookup", "arguments": {"a": 1}},
                {"id": "c2", "name": "lookup", "arguments": "{not json"},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    _client(handler).chat(history, [TOOL])
    sent = seen[0]["messages"]
    assert [c["function"]["arguments"] for c in sent[1]["tool_calls"]] == ['{"a": 1}', "{}"]
    assert sent[1]["content"] == ""
    assert sent[2] == {"role": "tool", "tool_call_id": "c1", "content": "ok"}


# ---------------------------------------------------------------- what comes back


def test_a_reply_becomes_a_turn_with_its_calls_and_counts() -> None:
    calls = [
        {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"a": 1}'}},
        {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": ""}},
        {"id": "c3", "type": "function", "function": {"name": "lookup", "arguments": "{bad"}},
    ]
    turn = _client(lambda r: _reply("text", calls, _usage(12))).chat([], [])
    assert turn == ModelTurn(
        text="text",
        calls=(
            ModelCall("c1", "lookup", {"a": 1}),
            ModelCall("c2", "lookup", {}),
            ModelCall("c3", "lookup", "{bad"),
        ),
        input_tokens=12,
        output_tokens=5,
    )


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 3}, "many"])
def test_a_missing_token_count_is_none_never_zero(usage: Any) -> None:
    turn = _client(lambda r: _reply("", None, usage)).chat([], [])
    if isinstance(usage, dict) and "prompt_tokens" in usage:
        assert (turn.input_tokens, turn.output_tokens) == (3, None)
    else:
        assert (turn.input_tokens, turn.output_tokens) == (None, None)


def test_a_reply_cut_off_at_the_output_limit_is_a_problem() -> None:
    client = _client(lambda r: _reply("part", None, _usage(), "length"), max_output_tokens=64)
    assert "64-token output limit" in (client.chat([], []).problem or "")
    assert _client(lambda r: _reply("done", None, _usage(), "stop")).chat([], []).problem is None


def test_a_context_window_400_is_a_problem_not_a_crash() -> None:
    text = "maximum context length is 16384 tokens"
    turn = _client(lambda r: httpx.Response(400, text=text)).chat([], [])
    assert "context window" in (turn.problem or "") and turn.text == "" and turn.calls == ()


def _conversation(
    turns: int,
    first: str = "start",
) -> list[dict[str, Any]]:
    """A conversation of `turns` user and assistant messages, each longer than the last."""
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"{first}{i}"}
        for i in range(turns)
    ]


def _sized(
    sizes: list[int],
) -> OpenAIChatClient:
    replies = iter(sizes)
    return _client(lambda r: _reply("", None, _usage(next(replies))))


def test_a_prompt_that_stops_growing_shows_the_server_cut_the_conversation() -> None:
    client = _sized([100, 200, 200, 150])
    problems = [client.chat(_conversation(n), []).problem for n in (1, 3, 5, 7)]
    assert problems[0] is None and problems[1] is None  # growing: fine
    assert "no more than the previous" in (problems[2] or "")  # 200 after 200
    assert "no more than the previous" in (problems[3] or "")  # 150 after 200


def test_independent_conversations_on_one_client_are_not_compared() -> None:
    client = _sized([100, 50])
    first = client.chat([{"role": "user", "content": "refund order 1"}], [])
    second = client.chat([{"role": "user", "content": "where is order 2"}], [])
    assert first.problem is None and second.problem is None


def test_a_longer_conversation_that_starts_differently_is_not_a_continuation() -> None:
    client = _sized([100, 50])
    client.chat(_conversation(1, first="a"), [])
    assert client.chat(_conversation(3, first="b"), []).problem is None


def test_the_same_request_sent_again_is_not_a_continuation() -> None:
    client = _sized([100, 100])
    client.chat(_conversation(1), [])
    assert client.chat(_conversation(1), []).problem is None


def test_a_continuation_with_a_shorter_prompt_is_flagged_after_an_independent_one() -> None:
    client = _sized([100, 50, 80, 60])
    client.chat(_conversation(1, first="a"), [])  # conversation A
    assert client.chat(_conversation(1, first="b"), []).problem is None  # B starts: not compared
    assert client.chat(_conversation(3, first="b"), []).problem is None  # B grows: fine
    assert "no more than the previous" in (
        client.chat(_conversation(5, first="b"), []).problem or ""
    )


def test_interleaved_conversations_compare_with_their_own_previous_turn() -> None:
    client = _sized([100, 50, 90, 80])
    assert client.chat(_conversation(1, first="a"), []).problem is None
    assert client.chat(_conversation(1, first="b"), []).problem is None
    problem = client.chat(_conversation(3, first="a"), []).problem
    assert "no more than the previous turn's 100" in (problem or "")
    assert client.chat(_conversation(3, first="b"), []).problem is None


def test_a_turn_with_no_prompt_count_resets_the_comparison() -> None:
    replies = iter([_usage(100), {"completion_tokens": 1}, _usage(50)])
    client = _client(lambda r: _reply("", None, next(replies)))
    problems = [client.chat(_conversation(n), []).problem for n in (1, 3, 5)]
    assert problems == [None, None, None]


# ---------------------------------------------------------------- failures


@pytest.mark.parametrize("status", [500, 502, 503])
def test_a_server_error_raises_with_the_servers_message(status: int) -> None:
    with pytest.raises(ModelServerError, match=f"HTTP {status}.*CUDA out of memory"):
        _client(lambda r: httpx.Response(status, text="CUDA out of memory")).chat([], [])


def test_a_transport_error_and_a_timeout_raise_a_server_error() -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ModelServerError, match="refused"):
        _client(refused).chat([], [])
    with pytest.raises(ModelServerError, match="ReadTimeout"):
        _client(slow).chat([], [])


@pytest.mark.parametrize("status", [400, 401, 404])
def test_any_other_client_error_is_a_configuration_mistake(status: int) -> None:
    with pytest.raises(ValueError, match=f"HTTP {status}"):
        _client(lambda r: httpx.Response(status, text="no such model")).chat([], [])


@pytest.mark.parametrize(
    "body",
    [{}, {"choices": []}, {"choices": [{}]}, {"choices": [{"message": "text"}]}, "not an object"],
)
def test_a_reply_with_no_message_is_a_server_error(body: Any) -> None:
    with pytest.raises(ModelServerError, match="holds no message"):
        _client(lambda r: httpx.Response(200, json=body)).chat([], [])


def test_a_reply_with_no_text_and_no_calls_is_a_turn_like_any_other() -> None:
    turn = _client(lambda r: _reply(None, None, _usage())).chat([], [])
    assert turn.text == "" and turn.calls == () and turn.problem is None


def test_the_timeout_is_applied_to_every_request() -> None:
    timeouts: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        return _reply("", None, _usage())

    _client(handler, timeout_s=600).chat([], [])
    assert timeouts == [600.0]


# ---------------------------------------------------------------- settings


def test_the_name_says_exactly_what_ran() -> None:
    assert _client(lambda r: _reply(), quantization="q4_K_M").name == (
        f"gemma-4-e4b@{REVISION}, q4_K_M"
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"revision": ""},
        {"quantization": "  "},
        {"model": ""},
        {"base_url": ""},
        {"base_url": "agents-vm:8000/v1"},
        {"revision": None},
        {"timeout_s": 0},
        {"timeout_s": -1},
        {"timeout_s": True},
        {"timeout_s": float("nan")},
        {"timeout_s": float("inf")},
        {"max_output_tokens": 0},
        {"max_output_tokens": 2.5},
        {"max_output_tokens": True},
    ],
)
def test_bad_settings_are_refused_before_any_request(overrides: dict[str, Any]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    with pytest.raises(ValueError):
        _client(handler, **overrides)


def test_the_factory_builds_the_http_client_only_when_none_is_given() -> None:
    built: list[float] = []

    def factory(timeout_s: float) -> httpx.Client:
        built.append(timeout_s)
        return httpx.Client(transport=httpx.MockTransport(lambda r: _reply("", None, _usage())))

    settings = {"base_url": BASE_URL, "model": "m", "revision": REVISION, "quantization": "bf16"}
    OpenAIChatClient(**settings, timeout_s=30, client_factory=factory).chat([], [])
    assert built == [30.0]
    given = httpx.Client(transport=httpx.MockTransport(lambda r: _reply("", None, _usage())))
    OpenAIChatClient(**settings, client=given, client_factory=factory)
    assert built == [30.0]


# ---------------------------------------------------------------- the wrappers


def test_the_wrappers_raise_their_own_error_class_that_is_also_a_model_server_error() -> None:
    server_down = lambda r: httpx.Response(503, text="down")  # noqa: E731
    with pytest.raises(AuditorServerError):
        _client(server_down, OpenAICompatibleAuditor).respond([], [])
    with pytest.raises(BuilderServerError):
        _client(server_down, OpenAICompatibleBuilder).respond([], [])
    assert issubclass(AuditorServerError, ModelServerError)
    assert issubclass(BuilderServerError, ModelServerError)
    assert not issubclass(AuditorServerError, BuilderServerError)


def test_both_wrappers_turn_the_same_reply_into_the_same_fields() -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    handler = lambda r: _reply("t", [call], _usage(7))  # noqa: E731
    for cls in (OpenAICompatibleAuditor, OpenAICompatibleBuilder):
        turn = _client(handler, cls).respond([], [TOOL])
        assert (turn.text, turn.input_tokens, turn.output_tokens, turn.problem) == ("t", 7, 5, None)
        assert [(c.call_id, c.name, c.arguments) for c in turn.calls] == [("c1", "lookup", {})]


def test_the_wrappers_keep_their_own_default_reply_limits() -> None:
    settings = {"base_url": BASE_URL, "model": "m", "revision": REVISION, "quantization": "bf16"}
    assert OpenAICompatibleAuditor(**settings).max_output_tokens == 4096
    assert OpenAICompatibleBuilder(**settings).max_output_tokens == 2048
    assert OpenAIChatClient(**settings).max_output_tokens == DEFAULT_MAX_OUTPUT_TOKENS


def test_the_shared_package_imports_nothing_from_a_section() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "tunecheck" / "agent_model"
    for path in root.glob("*.py"):
        for line in path.read_text().splitlines():
            if line.startswith(("from tunecheck", "import tunecheck")):
                assert line.startswith("from tunecheck.agent_model"), f"{path.name}: {line}"


# ---------------------------------------------------------------- the environment


_KEYS = ("BASE_URL", "MODEL", "REVISION", "QUANTIZATION", "API_KEY", "TIMEOUT_S")


def _clean_env(
    monkeypatch: pytest.MonkeyPatch,
    **values: str,
) -> None:
    monkeypatch.setattr("tunecheck.agent_model.config.load_dotenv", lambda: False)
    for agent in ("AUDITOR", "BUILDER", "DATA", "AGENT"):
        for key in (*_KEYS, "MAX_OUTPUT_TOKENS"):
            monkeypatch.delenv(f"TUNECHECK_{agent}_{key}", raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def _shared() -> dict[str, str]:
    return {
        "TUNECHECK_AGENT_BASE_URL": BASE_URL,
        "TUNECHECK_AGENT_MODEL": "gemma-4-e4b",
        "TUNECHECK_AGENT_REVISION": REVISION,
        "TUNECHECK_AGENT_QUANTIZATION": "bf16",
    }


def test_the_shared_names_serve_every_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch, **_shared())
    for agent in ("AUDITOR", "BUILDER", "DATA"):
        assert settings_from_env(agent)["base_url"] == BASE_URL
    assert chat_client_from_env("DATA").name == f"gemma-4-e4b@{REVISION}, bf16"


def _own(
    agent: str,
    **overrides: str,
) -> dict[str, str]:
    values = {
        "BASE_URL": "http://localhost:11434/v1",
        "MODEL": "gemma4:e4b",
        "REVISION": "b" * 40,
        "QUANTIZATION": "q4_K_M",
    }
    values.update(overrides)
    return {f"TUNECHECK_{agent}_{key}": value for key, value in values.items()}


def test_an_agents_own_group_replaces_the_shared_group_for_that_agent_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch, **_shared(), **_own("BUILDER"))
    builder = settings_from_env("BUILDER")
    assert (builder["model"], builder["revision"], builder["quantization"]) == (
        "gemma4:e4b",
        "b" * 40,
        "q4_K_M",
    )
    assert settings_from_env("AUDITOR")["model"] == "gemma-4-e4b"


def test_a_half_set_own_group_is_refused_not_mixed_with_the_shared_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    own = {
        "TUNECHECK_AUDITOR_BASE_URL": "http://localhost:11434/v1",
        "TUNECHECK_AUDITOR_MODEL": "gemma4:e4b",
    }
    _clean_env(monkeypatch, **_shared(), **own)
    with pytest.raises(ValueError) as error:
        settings_from_env("AUDITOR")
    message = str(error.value)
    assert "TUNECHECK_AUDITOR_REVISION" in message and "TUNECHECK_AUDITOR_QUANTIZATION" in message
    assert "TUNECHECK_AUDITOR_MODEL'" not in message


def test_the_shared_api_key_is_not_sent_to_an_agents_own_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch, **_shared(), **_own("AUDITOR"), TUNECHECK_AGENT_API_KEY="shared-secret")
    assert settings_from_env("AUDITOR")["api_key"] is None
    assert settings_from_env("BUILDER")["api_key"] == "shared-secret"
    _clean_env(monkeypatch, **_shared(), **_own("AUDITOR", API_KEY="own-key"))
    assert settings_from_env("AUDITOR")["api_key"] == "own-key"


def test_an_own_api_key_alone_does_not_borrow_the_shared_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch, **_shared(), TUNECHECK_DATA_API_KEY="k")
    with pytest.raises(ValueError, match="TUNECHECK_DATA_BASE_URL"):
        settings_from_env("DATA")


def test_the_limits_still_fall_back_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(
        monkeypatch,
        **_own("AUDITOR"),
        TUNECHECK_AGENT_TIMEOUT_S="30",
        TUNECHECK_AUDITOR_MAX_OUTPUT_TOKENS="99",
    )
    settings = settings_from_env("AUDITOR")
    assert (settings["timeout_s"], settings["max_output_tokens"]) == (30.0, 99)


def test_a_bad_shared_number_names_the_shared_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch, **_shared(), TUNECHECK_AGENT_TIMEOUT_S="abc")
    with pytest.raises(ValueError, match="TUNECHECK_AGENT_TIMEOUT_S"):
        settings_from_env("AUDITOR")


def test_a_blank_own_value_falls_back_to_the_shared_one(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch, **_shared(), TUNECHECK_AUDITOR_MODEL="   ")
    assert settings_from_env("AUDITOR")["model"] == "gemma-4-e4b"


def test_missing_variables_are_named_by_the_agents_own_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch, TUNECHECK_AGENT_BASE_URL=BASE_URL)
    with pytest.raises(ValueError) as error:
        settings_from_env("DATA")
    message = str(error.value)
    for key in ("MODEL", "REVISION", "QUANTIZATION"):
        assert env_name("DATA", key) in message
    assert env_name("DATA", "BASE_URL") not in message.split("optional")[0]


def test_an_unset_agent_with_nothing_shared_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(ValueError, match="TUNECHECK_TRAINING_BASE_URL"):
        chat_client_from_env("training")


def test_optional_settings_and_a_bad_number_that_names_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch, **_shared(), TUNECHECK_AGENT_TIMEOUT_S="30")
    settings = settings_from_env("DATA", default_max_output_tokens=777)
    assert (settings["timeout_s"], settings["max_output_tokens"], settings["api_key"]) == (
        30.0,
        777,
        None,
    )
    _clean_env(monkeypatch, **_shared(), TUNECHECK_DATA_MAX_OUTPUT_TOKENS="lots")
    with pytest.raises(ValueError, match="TUNECHECK_DATA_MAX_OUTPUT_TOKENS"):
        settings_from_env("DATA")


def test_the_wrappers_read_the_shared_names_too(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch, **_shared())
    monkeypatch.setattr("tunecheck.audit.openai_auditor.load_dotenv", lambda: False)
    monkeypatch.setattr("tunecheck.sandbox.openai_builder.load_dotenv", lambda: False)
    from tunecheck.audit.openai_auditor import auditor_model_from_env
    from tunecheck.sandbox.openai_builder import builder_model_from_env

    assert auditor_model_from_env().name == builder_model_from_env().name
