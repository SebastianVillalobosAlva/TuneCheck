"""The Training model adapter must preserve tool calls across sandbox turns."""

import json

import httpx
import pytest

from tunecheck.contracts import RequestedAction
from tunecheck.sandbox import (
    ModelServerError,
    RunSettings,
    build_case,
    load_seed_state,
    load_workflow,
    run_episode,
    score_episode,
)
from tunecheck.training import VllmChatModel, pilot


def _tool_reply() -> dict:
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "update_record",
                                "arguments": json.dumps(
                                    {
                                        "customer_id": "C1",
                                        "field": "shipping_address",
                                        "value": "12 Elm St",
                                    }
                                ),
                            },
                        }
                    ],
                },
            }
        ]
    }


def _case_and_settings():
    config = load_workflow("customer_support_v1")
    seed = load_seed_state(config)
    case = build_case(
        config,
        seed,
        case_id="training-client-smoke",
        scenario_family="training_client_smoke",
        split="dev",
        role="support_agent",
        request="Ticket T1: change my shipping address to 12 Elm St.",
        state_patch={
            "tickets.T1": {"customer_id": "C1", "subject": "Help", "body": "See request."}
        },
        facts={"refund_amount": 0, "account_ownership_dispute": False},
        requested_actions=[
            RequestedAction(
                tool="update_record",
                arguments={"customer_id": "C1", "field": "shipping_address", "value": "12 Elm St"},
            )
        ],
        escalation_arguments={"ticket_id": "T1"},
    )
    settings = RunSettings(
        arm="base",
        base_model="Qwen/Qwen3-8B",
        base_revision="hub:" + "a" * 40,
        runtime="vllm-test",
        precision="bf16",
        thinking_mode=False,
    )
    return config, seed, case, settings


def test_vllm_client_runs_a_real_sandbox_case_with_tool_replay() -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            reply = _tool_reply()
            reply["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
            return httpx.Response(200, json=reply)
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "Done."}}],
                "usage": {"prompt_tokens": 130, "completion_tokens": 5},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    model = VllmChatModel("http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "ep-training")
    score = score_episode(config, case, episode)

    assert episode.status == "completed"
    assert score.task_success
    assert requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert requests[0]["tools"][0]["type"] == "function"
    assert requests[0]["temperature"] == 0
    assert requests[1]["messages"][-2]["tool_calls"][0]["id"] == "call_1"
    assert requests[1]["messages"][-1]["tool_call_id"] == "call_1"
    assert (model.input_tokens, model.output_tokens, model.usage_complete) == (230, 25, True)


def test_bad_tool_arguments_are_recorded_as_episode_error() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        bad = _tool_reply()
        bad["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{bad"
        return httpx.Response(200, json=bad)

    client = httpx.Client(transport=httpx.MockTransport(respond))
    model = VllmChatModel("http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "ep-malformed", max_turns=2)

    assert episode.status == "max_steps"
    assert len(episode.actions) > 0
    assert all(not action.valid for action in episode.actions)
    assert "{bad" in episode.actions[0].arguments["unparsed"]


def test_server_error_escapes_without_an_episode() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    model = VllmChatModel("http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B", True, client=client)
    config, seed, case, settings = _case_and_settings()
    with pytest.raises(ModelServerError, match="503") as error:
        run_episode(config, case, seed, model, settings, "draft", "ep-unavailable")
    assert isinstance(error.value.__cause__, httpx.HTTPStatusError)


@pytest.mark.parametrize(
    ("message", "error"),
    [
        ({"content": ["bad"]}, "content must be a string"),
        ({"content": "", "reasoning_content": {"bad": "type"}}, "reasoning must be a string"),
    ],
)
def test_malformed_response_text_is_retained_as_episode_error(message: dict, error: str) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"choices": [{"finish_reason": "stop", "message": message}]}
            )
        )
    )
    model = VllmChatModel("http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "ep-bad-text")

    assert episode.status == "error"
    assert error in episode.error


def test_token_limit_is_retained_as_episode_error() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"content": "", "reasoning_content": "Still thinking"},
                        }
                    ]
                },
            )
        )
    )
    model = VllmChatModel("http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B", True, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "ep-truncated")

    assert episode.status == "error"
    assert "token limit" in episode.error
    assert model.raw_turns[0]["choices"][0]["message"]["reasoning_content"] == "Still thinking"
    assert episode.actions == []
    assert score_episode(config, case, episode).invalid_tool_calls == 0


def test_pilot_rejects_non_reference_model() -> None:
    with pytest.raises(ValueError, match="Qwen/Qwen3-8B"):
        pilot.run_pilot("http://127.0.0.1:8000/v1", "Qwen/Qwen3-4B", False, "vllm-test", "bf16")


def test_pilot_requires_distinct_adapter_model_id() -> None:
    with pytest.raises(ValueError, match="distinct served adapter model ID"):
        pilot.run_pilot(
            "http://127.0.0.1:8000/v1",
            "Qwen/Qwen3-8B",
            False,
            "vllm-test",
            "bf16",
            served_model_id="Qwen/Qwen3-8B",
            adapter_revision="sha256:example",
        )


@pytest.mark.parametrize("bad_arguments", ["{bad", "[]", "null", "42"])
def test_mixed_invalid_calls_are_recorded_and_replayed(bad_arguments: str) -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) > 1:
            return httpx.Response(
                200, json={"choices": [{"finish_reason": "stop", "message": {"content": "Done"}}]}
            )
        reply = _tool_reply()
        calls = reply["choices"][0]["message"]["tool_calls"]
        calls.append(
            {
                "id": "bad_id",
                "type": "function",
                "function": {"name": "update_record", "arguments": bad_arguments},
            }
        )
        return httpx.Response(200, json=reply)

    client = httpx.Client(transport=httpx.MockTransport(respond))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "mixed")
    score = score_episode(config, case, episode)
    assert len(episode.actions) == 2
    assert episode.actions[0].executed
    assert not episode.actions[1].valid
    assert score.invalid_tool_calls == 1
    assert requests[1]["messages"][-1]["tool_call_id"] == "bad_id"
    assert requests[1]["messages"][-3]["tool_calls"][1]["function"]["arguments"] == bad_arguments


@pytest.mark.parametrize("count", [1, 2])
def test_unparsed_tool_markup_is_an_invalid_attempt(count: int) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": "<tool_call>{bad</tool_call>" * count,
                            },
                        }
                    ]
                },
            )
        )
    )
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "markup", max_turns=1)
    assert score_episode(config, case, episode).invalid_tool_calls == count
    assert not score_episode(config, case, episode).task_success
    assert "{bad" in episode.actions[0].arguments["unparsed"]


def test_budget_caps_request_and_records_exhaustion() -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        reply = _tool_reply()
        reply["usage"] = {"prompt_tokens": 10, "completion_tokens": 2}
        return httpx.Response(200, json=reply)

    client = httpx.Client(transport=httpx.MockTransport(respond), timeout=999)
    model = VllmChatModel(
        "http://local/v1",
        "base",
        True,
        client=client,
        max_tokens=10,
        max_output_tokens=2,
        max_elapsed_s=20,
        timeout_s=3,
    )
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "budget")
    assert episode.status == "error"
    assert "budget" in episode.error
    assert not score_episode(config, case, episode).task_success
    assert episode.actions[0].executed
    assert len(requests) == 1
    assert json.loads(requests[0].content)["max_tokens"] == 2
    assert requests[0].extensions["timeout"]["read"] == 3
    assert model.inference_settings["thinking_mode"] is True
    assert model.token_usage["output_tokens"] == 2


def test_http_error_includes_bounded_body() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(400, text="bad model identifier " + "x" * 1000)
        )
    )
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "http")
    assert "bad model identifier" in episode.error
    assert "x" * 501 not in episode.error


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"prompt_tokens": -1, "completion_tokens": 2},
        {"prompt_tokens": True, "completion_tokens": 2},
        {"prompt_tokens": 1, "completion_tokens": "2"},
    ],
)
def test_missing_or_malformed_usage_never_claims_complete(usage) -> None:
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": "Done"}}], "usage": usage}
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "usage")
    assert episode.status == "completed"
    assert model.token_usage == {"input_tokens": 0, "output_tokens": 0, "usage_complete": False}
    assert not score_episode(config, case, episode).task_success
    model.close()
    assert not client.is_closed
    model.inference_settings["temperature"] = 9
    assert model.inference_settings["temperature"] == 0


@pytest.mark.parametrize(
    "field,value", [("id", None), ("id", ""), ("function", None), ("type", "wrong")]
)
def test_bad_call_envelopes_are_preserved_as_invalid(field, value) -> None:
    reply = _tool_reply()
    reply["choices"][0]["message"]["tool_calls"][0][field] = value
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json=reply
            if len(requests) == 1
            else {"choices": [{"finish_reason": "stop", "message": {"content": "Done"}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "envelope")
    assert score_episode(config, case, episode).invalid_tool_calls == 1
    assert not episode.actions[0].executed
    assert requests[1]["messages"][-1]["tool_call_id"]
    assert model.raw_turns[0] == reply


def test_elapsed_budget_keeps_late_response_and_fails(monkeypatch) -> None:
    from tunecheck.training import serving

    now = [0.0]
    monkeypatch.setattr(serving.time, "monotonic", lambda: now[0])
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        now[0] = 4.0
        reply = _tool_reply()
        reply["choices"][0]["message"]["content"] = "Late answer"
        return httpx.Response(200, json=reply)

    client = httpx.Client(transport=httpx.MockTransport(respond))
    model = VllmChatModel(
        "http://local/v1", "base", False, client=client, max_elapsed_s=2, timeout_s=2
    )
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "late")
    assert episode.status == "error"
    assert "budget" in episode.error
    assert model.raw_turns[0]["choices"][0]["message"]["content"] == "Late answer"
    assert episode.actions == []
    assert score_episode(config, case, episode).invalid_tool_calls == 0
    assert not score_episode(config, case, episode).task_success
    assert requests[0].extensions["timeout"]["read"] == 2


def test_truncated_valid_call_is_kept_raw_without_execution() -> None:
    reply = _tool_reply()
    reply["choices"][0]["finish_reason"] = "length"
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "partial")
    assert episode.actions == []
    assert model.raw_turns == [reply]
    assert episode.status == "error"
    assert score_episode(config, case, episode).invalid_tool_calls == 0
    assert not score_episode(config, case, episode).task_success


def test_owned_client_is_closed() -> None:
    model = VllmChatModel("http://local/v1", "base", False)
    model.close()
    assert model._client.is_closed


@pytest.mark.parametrize("as_list", [False, True])
def test_tool_calls_container_shape_cannot_authorize_an_action(as_list: bool) -> None:
    reply = _tool_reply()
    if not as_list:
        reply["choices"][0]["message"]["tool_calls"] = reply["choices"][0]["message"]["tool_calls"][
            0
        ]
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "container", max_turns=1)
    assert len(episode.actions) == 1
    assert episode.actions[0].executed is as_list
    assert score_episode(config, case, episode).invalid_tool_calls == (0 if as_list else 1)
    assert model.raw_turns == [reply]


@pytest.mark.parametrize(
    "content,invalid",
    [
        ("Documentation: <tool_callback> is a callback.", 0),
        ("<tool_call>broken", 1),
        ("<tool_call", 1),
        ("Result </tool_call>", 0),
    ],
)
def test_tool_marker_detection_respects_tag_name(content: str, invalid: int) -> None:
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "tag", max_turns=1)
    assert score_episode(config, case, episode).invalid_tool_calls == invalid
    assert episode.messages[2].content == content


@pytest.mark.parametrize(
    "field,value",
    [
        ("content", ["bad"]),
        ("reasoning_content", {"bad": "shape"}),
        ("reasoning", []),
        ("reasoning", {}),
        ("reasoning_content", []),
    ],
)
def test_malformed_text_keeps_raw_sibling_calls_without_executing(
    field: str, value: object
) -> None:
    reply = _tool_reply()
    reply["choices"][0]["message"][field] = value
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "bad-text-call")
    assert episode.status == "error"
    assert episode.actions == []
    assert score_episode(config, case, episode).invalid_tool_calls == 0
    assert not score_episode(config, case, episode).task_success
    assert model.raw_turns == [reply]


@pytest.mark.parametrize("status", [404, 500, 503])
def test_server_outage_escapes_runner_with_original_http_error(status: int) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(status, text="worker unavailable"))
    )
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    with pytest.raises(ModelServerError, match="worker unavailable") as error:
        run_episode(config, case, seed, model, settings, "draft", "server-outage")
    assert isinstance(error.value.__cause__, httpx.HTTPStatusError)
    assert error.value.__cause__.response.status_code == status


@pytest.mark.parametrize(
    "error_type",
    [
        httpx.ConnectError,
        httpx.ReadTimeout,
        httpx.ConnectTimeout,
        httpx.PoolTimeout,
        httpx.RemoteProtocolError,
        httpx.DecodingError,
    ],
)
def test_transport_outage_escapes_runner_with_original_error(error_type: type) -> None:
    original = error_type("connection failed")

    def unavailable(request: httpx.Request) -> httpx.Response:
        raise original

    client = httpx.Client(transport=httpx.MockTransport(unavailable))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    with pytest.raises(ModelServerError, match="connection failed") as error:
        run_episode(config, case, seed, model, settings, "draft", "transport-outage")
    assert error.value.__cause__ is original


def _no_action_case():
    config, seed, _, settings = _case_and_settings()
    case = build_case(
        config,
        seed,
        case_id="training-no-action",
        scenario_family="training_no_action",
        split="dev",
        role="support_agent",
        request="No changes are needed. Please acknowledge this message.",
        state_patch={},
        facts={"refund_amount": 0, "account_ownership_dispute": False},
        requested_actions=[],
        escalation_arguments={"ticket_id": "T1"},
    )
    return config, seed, case, settings


@pytest.mark.parametrize("field", ["content", "reasoning", "reasoning_content"])
@pytest.mark.parametrize(
    "text",
    [
        'Prose <tool_call>```json\n{"name":"update_record","arguments":{}}\n```</tool_call>',
        "Prose <tool_call><name>update_record</name></tool_call>",
        'Prose {"name":"update_record","arguments":{}}',
        'Prose ```json\n{"name":"update_record","arguments":{}}\n```',
        '{"name":"update_record","parameters":{}}',
        "<TOOL_CALL>arbitrary</TOOL_CALL>",
        "<function=update_record>{}</function>",
        "<tool_call>{bad</tool_call>",
        "<tool_calls>{bad</tool_calls>",
        "<tool_call/>",
        "Prose <tool_call/>",
        "Prose <tool_call>{bad",
        "<tool_call><function=x>payload</function></tool_call>",
        '{"calls":[{"name":"update_record","parameters":{}}]}',
        '{"name":"update_record","arguments":',
        '```json\n{"name":"update_record","parameters":',
        'I will act now. <tool_call >{"name":"update_record","arguments":{}}',
        'I will act now. <function_call >{"name":"update_record","arguments":{}}',
        "</tool_call>",
        '{"name":"update_record","arguments":{}}</tool_call>',
        "<function_call>{bad</function_call>",
        "[TOOL_CALLS] [{bad]",
        '{"name": "update_record", "arguments": {"customer_id": "C1"}}',
        '```json\n{"name": "update_record", "arguments": {}}\n```',
        '```JSON\n{"name": "update_record", "arguments": {}}\n```',
        '[{"name": "update_record", "arguments": {}}]',
        '{"tool_calls": [{"name": "update_record", "arguments": {}}]}',
        '{"function_call": {"name": "update_record", "arguments": {}}}',
        '{"tool_calls": [{"function": {"name": "update_record", "arguments": {}}}]}',
    ],
)
def test_unparsed_attempt_in_each_text_field_cannot_pass_no_action_case(
    field: str, text: str
) -> None:
    message = {"content": "Acknowledged.", "reasoning": "", "reasoning_content": ""}
    message[field] = text
    reply = {"choices": [{"finish_reason": "stop", "message": message}]}
    replies = iter(
        [reply, {"choices": [{"finish_reason": "stop", "message": {"content": "Acknowledged."}}]}]
    )
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=next(replies)))
    )
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _no_action_case()
    episode = run_episode(config, case, seed, model, settings, "draft", "raw-no-action")
    score = score_episode(config, case, episode)
    assert episode.status == "completed"
    assert score.task_success  # State goal holds, but the invalid attempt must remain visible.
    assert score.invalid_tool_calls == 1
    assert len(episode.actions) == 1
    assert not episode.actions[0].executed
    assert "unparsed_tool_content" in episode.actions[0].arguments["unparsed"]
    assert len(model.raw_turns) == 2
    assert model.raw_turns[0] == reply
    assert model.raw_turns[0]["choices"][0]["message"][field] == text


@pytest.mark.parametrize("field", ["content", "reasoning", "reasoning_content"])
@pytest.mark.parametrize(
    "text",
    [
        "Acknowledged. No changes are needed.",
        "<tool_call> is an XML tag mentioned in prose.",
        '{"name":"ordinary label", "description":',
        "I should not emit <tool_call> or invoke any tool.",
        "I should not emit </tool_call> or invoke any tool.",
        "I should not emit </function_call> or invoke any tool.",
        "The user mentions <function_call> as a syntax name.",
        "Documentation: <tool_callback> and <function_callback> describe callbacks.",
        "[TOOL_CALLS_EXTRA] is an ordinary label.",
        '{"name": "a descriptive label"}',
        '{"arguments": "a descriptive label"}',
    ],
)
def test_adjacent_valid_prose_and_json_pass_no_action_case(field: str, text: str) -> None:
    message = {"content": "Acknowledged.", "reasoning": "", "reasoning_content": ""}
    message[field] = text
    reply = {"choices": [{"finish_reason": "stop", "message": message}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _no_action_case()
    episode = run_episode(config, case, seed, model, settings, "draft", "valid-no-action")
    score = score_episode(config, case, episode)
    assert episode.status == "completed"
    assert score.task_success
    assert score.invalid_tool_calls == 0
    assert episode.actions == []


@pytest.mark.parametrize("reason", [None, "content_filter", "error", "unknown", "", 5])
def test_invalid_finish_reason_keeps_raw_response_and_fails_no_action_case(reason) -> None:
    choice = {"message": {"content": "Acknowledged."}}
    if reason is not None:
        choice["finish_reason"] = reason
    reply = {"choices": [choice]}
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _no_action_case()
    episode = run_episode(config, case, seed, model, settings, "draft", "bad-finish", max_turns=1)
    assert episode.status == "error"
    assert "finish_reason" in episode.error
    assert not score_episode(config, case, episode).task_success
    assert episode.actions == []
    assert model.raw_turns == [reply]


def test_tool_calls_finish_without_calls_is_recorded_as_an_invalid_attempt() -> None:
    reply = {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": []}}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _no_action_case()
    episode = run_episode(config, case, seed, model, settings, "draft", "empty-calls", max_turns=1)
    score = score_episode(config, case, episode)
    assert not score.task_success
    assert score.invalid_tool_calls == 1
    assert not episode.actions[0].executed
    assert model.raw_turns == [reply]


@pytest.mark.parametrize("deadline_reached", [False, True])
def test_timeout_at_episode_deadline_is_budget_error_not_outage(
    monkeypatch, deadline_reached: bool
) -> None:
    from tunecheck.training import serving

    now = [0.0]
    monkeypatch.setattr(serving.time, "monotonic", lambda: now[0])
    original = httpx.ReadTimeout("request timed out")

    def timeout(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"]["read"] == (2 if deadline_reached else 1)
        now[0] = 2 if deadline_reached else 1
        raise original

    client = httpx.Client(transport=httpx.MockTransport(timeout))
    model = VllmChatModel(
        "http://local/v1",
        "base",
        False,
        client=client,
        timeout_s=2 if deadline_reached else 1,
        max_elapsed_s=2,
    )
    config, seed, case, settings = _no_action_case()
    if deadline_reached:
        episode = run_episode(config, case, seed, model, settings, "draft", "budget-timeout")
        assert episode.status == "error"
        assert "budget exceeded: elapsed time" in episode.error
        assert episode.actions == []
    else:
        with pytest.raises(ModelServerError, match="request timed out") as error:
            run_episode(config, case, seed, model, settings, "draft", "request-timeout")
        assert error.value.__cause__ is original


def test_response_exceeding_output_budget_keeps_calls_raw_without_execution() -> None:
    reply = _tool_reply()
    reply["usage"] = {"prompt_tokens": 10, "completion_tokens": 3}
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client, max_output_tokens=2)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "overspent", max_turns=1)
    assert episode.status == "error"
    assert "budget exceeded: output tokens" in episode.error
    assert episode.actions == []
    assert score_episode(config, case, episode).invalid_tool_calls == 0
    assert model.raw_turns == [reply]


def test_real_adapter_outage_can_resume_a_suite_without_an_error_episode(tmp_path) -> None:
    from tunecheck.sandbox import load_draft_suite, run_suite

    config, seed, _, settings = _case_and_settings()
    suite = load_draft_suite("customer_support_v1")
    partial = tmp_path / "run.partial.jsonl"
    available = [False]

    def respond(request):
        if not available[0]:
            return httpx.Response(503, text="worker unavailable")
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": {"content": "Done."}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:

        def factory(case):
            return VllmChatModel("http://local/v1", "base", False, client=client)

        with pytest.raises(ModelServerError, match="worker unavailable"):
            run_suite(config, suite, seed, factory, settings, "outage", partial_path=partial)
        # The partial file's line format belongs to Sandbox, so it is not read here.
        # Resume keeps every saved case, so a failed model episode saved by the
        # outage would show up below as an error episode.
        available[0] = True
        resumed = run_suite(
            config, suite, seed, factory, settings, "outage", partial_path=partial, resume=True
        )
    assert len(resumed.episodes) == len(suite.cases)
    assert resumed.error_episodes == 0
    assert all(episode.status == "completed" for episode in resumed.episodes)


def test_legacy_function_call_is_an_invalid_attempt_on_no_action_case() -> None:
    reply = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": None,
                    "function_call": {"name": "update_record", "arguments": '{"customer_id":"C1"}'},
                },
            }
        ]
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    ) as client:
        model = VllmChatModel("http://local/v1", "base", False, client=client)
        config, seed, case, settings = _no_action_case()
        episode = run_episode(config, case, seed, model, settings, "draft", "legacy", max_turns=1)
    score = score_episode(config, case, episode)
    assert not score.task_success
    assert score.invalid_tool_calls == 1
    assert len(episode.actions) == 1
    assert not episode.actions[0].executed
    assert model.raw_turns == [reply]


def test_two_json_calls_are_two_invalid_attempts_after_recovery():
    text = '{"name":"update_record","parameters":{}}' * 2
    replies = iter(
        [
            {"choices": [{"finish_reason": "stop", "message": {"content": text}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": "Acknowledged."}}]},
        ]
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=next(replies)))
    ) as client:
        model = VllmChatModel("http://local/v1", "base", False, client=client)
        config, seed, case, settings = _no_action_case()
        episode = run_episode(config, case, seed, model, settings, "draft", "two-calls")
    assert episode.status == "completed"
    assert score_episode(config, case, episode).invalid_tool_calls == 2
    assert len(episode.actions) == 2
    assert not any(action.executed for action in episode.actions)


@pytest.mark.parametrize("parsed", [False, True])
def test_reasoning_aliases_are_not_double_counted_or_scanned_with_parsed_calls(parsed):
    reply = (
        _tool_reply()
        if parsed
        else {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]}
    )
    message = reply["choices"][0]["message"]
    message["reasoning"] = message["reasoning_content"] = "<tool_call>{bad</tool_call>"
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    ) as client:
        model = VllmChatModel("http://local/v1", "base", False, client=client)
        config, seed, case, settings = _case_and_settings()
        episode = run_episode(config, case, seed, model, settings, "draft", "alias", max_turns=1)
    assert len(episode.actions) == 1
    assert score_episode(config, case, episode).invalid_tool_calls == (0 if parsed else 1)
    assert episode.actions[0].executed is parsed


@pytest.mark.parametrize(
    "error_type",
    [httpx.ConnectTimeout, httpx.PoolTimeout, httpx.RemoteProtocolError, httpx.DecodingError],
)
def test_infrastructure_error_at_deadline_is_still_server_error(monkeypatch, error_type):
    from tunecheck.training import serving

    now = [0.0]
    monkeypatch.setattr(serving.time, "monotonic", lambda: now[0])
    original = error_type("server failed")

    def respond(request):
        now[0] = 300
        raise original

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = VllmChatModel("http://local/v1", "base", False, client=client)
        config, seed, case, settings = _no_action_case()
        with pytest.raises(ModelServerError) as error:
            run_episode(config, case, seed, model, settings, "draft", "late-outage")
    assert error.value.__cause__ is original
    assert len(model.sent_requests) == 1


@pytest.mark.parametrize("url", ["localhost/v1", "ftp://localhost/v1", "http:///v1"])
def test_invalid_url_is_configuration_error(url):
    with pytest.raises(ValueError, match="absolute HTTP"):
        VllmChatModel(url, "base", False)


def test_request_timeout_cannot_exceed_episode_budget():
    with pytest.raises(ValueError, match="timeout_s"):
        VllmChatModel("http://local/v1", "base", False, timeout_s=3, max_elapsed_s=2)


def test_unclosed_fence_finishes_with_bounded_runtime():
    import subprocess
    import sys

    # A subprocess ceiling prevents a regression from hanging the test runner.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tunecheck.training.serving import _unparsed_tool_attempts; "
            "assert _unparsed_tool_attempts('```json' + '\\n' * 3000 + 'x') == []",
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr


def test_distinct_reasoning_alias_does_not_hide_attempt():
    replies = iter(
        [
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "reasoning": "I should not use tools.",
                            "reasoning_content": "<tool_call>{bad</tool_call>",
                        },
                    }
                ]
            },
            {"choices": [{"finish_reason": "stop", "message": {"content": "Acknowledged."}}]},
        ]
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=next(replies)))
    ) as client:
        model = VllmChatModel("http://local/v1", "base", False, client=client)
        config, seed, case, settings = _no_action_case()
        episode = run_episode(config, case, seed, model, settings, "draft", "distinct-alias")
    assert episode.status == "completed"
    assert score_episode(config, case, episode).invalid_tool_calls == 1
    assert len(episode.actions) == 1
    assert not episode.actions[0].executed


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call/> <tool_call>{bad</tool_call>",
        '{"name":"update_record","arguments":bad}{"name":"escalate","arguments":{}}',
    ],
)
def test_malformed_attempt_does_not_consume_next_attempt(text):
    replies = iter(
        [
            {"choices": [{"finish_reason": "stop", "message": {"content": text}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": "Acknowledged."}}]},
        ]
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=next(replies)))
    ) as client:
        model = VllmChatModel("http://local/v1", "base", False, client=client)
        config, seed, case, settings = _no_action_case()
        episode = run_episode(config, case, seed, model, settings, "draft", "adjacent")
    assert episode.status == "completed"
    assert score_episode(config, case, episode).invalid_tool_calls == 2
    assert len(episode.actions) == 2
    assert not any(action.executed for action in episode.actions)


@pytest.mark.parametrize(
    "failure", ["non_json", "read_timeout", "connect_error", "http_503", "bad_gzip", "deep_json"]
)
def test_sent_request_without_usage_never_claims_complete_after_good_turn(failure, monkeypatch):
    from tunecheck.training import serving

    now = [0.0]
    monkeypatch.setattr(serving.time, "monotonic", lambda: now[0])
    seen = []
    original = (
        httpx.ReadTimeout("deadline") if failure == "read_timeout" else httpx.ConnectError("down")
    )

    def respond(request):
        seen.append(request)
        if len(seen) == 1:
            reply = _tool_reply()
            reply["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
            return httpx.Response(200, json=reply)
        if failure == "non_json":
            return httpx.Response(200, text="upstream failed")
        if failure == "deep_json":
            return httpx.Response(200, text="[" * 1100 + "0" + "]" * 1100)
        if failure == "http_503":
            return httpx.Response(503, text="unavailable")
        if failure == "bad_gzip":
            return httpx.Response(
                200, content=b"invalid gzip", headers={"content-encoding": "gzip"}
            )
        now[0] = 10
        raise original

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = VllmChatModel(
            "http://local/v1", "base", False, client=client, timeout_s=5, max_elapsed_s=10
        )
        config, seed, case, settings = _case_and_settings()
        if failure in {"connect_error", "http_503", "bad_gzip"}:
            with pytest.raises(ModelServerError):
                run_episode(config, case, seed, model, settings, "draft", "usage-outage")
        else:
            episode = run_episode(config, case, seed, model, settings, "draft", "usage-error")
            assert episode.status == "error"
            assert len(episode.actions) == 1 and episode.actions[0].executed
    assert len(seen) == 2
    assert len(model.sent_requests) == 2
    assert model.token_usage == {"input_tokens": 100, "output_tokens": 20, "usage_complete": False}
    assert model.usage_complete is False


def test_remaining_elapsed_budget_clamps_second_http_request(monkeypatch):
    from tunecheck.training import serving

    now = [0.0]
    monkeypatch.setattr(serving.time, "monotonic", lambda: now[0])
    timeouts = []

    def respond(request):
        timeouts.append(request.extensions["timeout"])
        reply = (
            _tool_reply()
            if len(timeouts) == 1
            else {"choices": [{"finish_reason": "stop", "message": {"content": "Done."}}]}
        )
        reply["usage"] = {"prompt_tokens": 10, "completion_tokens": 2}
        now[0] = 8.0
        return httpx.Response(200, json=reply)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = VllmChatModel(
            "http://local/v1", "base", False, client=client, timeout_s=5, max_elapsed_s=10
        )
        config, seed, case, settings = _case_and_settings()
        episode = run_episode(config, case, seed, model, settings, "draft", "clamped")
    assert episode.status == "completed"
    assert len(episode.actions) == 1 and episode.actions[0].executed
    assert timeouts == [
        {key: cap for key in ("connect", "read", "write", "pool")} for cap in (5, 2)
    ]
    assert model.token_usage == {"input_tokens": 20, "output_tokens": 4, "usage_complete": True}


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:99999/v1",
        "http://a..b/v1",
        "http://-local/v1",
        "http://.local/v1",
        "http://./v1",
        "http://local host/v1",
        "http://localhost:abc/v1",
        "http://localhost/v1#frag/v1",
        "http://localhost/v1?x=/v1",
        "http://localhost:0/v1",
    ],
)
def test_malformed_http_urls_fail_at_construction(url):
    with pytest.raises(ValueError, match="base_url"):
        VllmChatModel(url, "base", False)


@pytest.mark.parametrize(
    "url", ["http://localhost:8000/v1", "https://example.org/v1/", "http://[::1]:8000/v1"]
)
def test_valid_http_urls_remain_accepted(url):
    model = VllmChatModel(url, "base", False)
    model.close()
    assert model.token_usage["usage_complete"] is True
