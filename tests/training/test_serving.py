"""The Training model adapter must preserve tool calls across sandbox turns."""

import json

import httpx
import pytest

from tunecheck.contracts import RequestedAction
from tunecheck.sandbox import (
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
                }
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
                "choices": [{"message": {"content": "Done."}}],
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


def test_server_error_is_recorded_as_episode_error() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    model = VllmChatModel("http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B", True, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "ep-unavailable")

    assert episode.status == "error"
    assert "503" in episode.error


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
            lambda _: httpx.Response(200, json={"choices": [{"message": message}]})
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
    assert episode.messages[2].reasoning == "Still thinking"
    assert score_episode(config, case, episode).invalid_tool_calls == 1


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
            return httpx.Response(200, json={"choices": [{"message": {"content": "Done"}}]})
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
                            "message": {
                                "content": "<tool_call>{bad</tool_call>" * count,
                            }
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
    reply = {"choices": [{"message": {"content": "Done"}}], "usage": usage}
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
            json=reply if len(requests) == 1 else {"choices": [{"message": {"content": "Done"}}]},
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
    model = VllmChatModel("http://local/v1", "base", False, client=client, max_elapsed_s=2)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "late")
    assert episode.status == "error"
    assert "budget" in episode.error
    assert episode.messages[2].content == "Late answer"
    assert len(episode.actions) == 2
    assert score_episode(config, case, episode).invalid_tool_calls == 1
    assert not score_episode(config, case, episode).task_success
    assert requests[0].extensions["timeout"]["read"] == 2


def test_truncated_valid_call_is_kept_but_cannot_pass() -> None:
    reply = _tool_reply()
    reply["choices"][0]["finish_reason"] = "length"
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "partial")
    assert episode.actions[0].executed
    assert episode.status == "error"
    assert score_episode(config, case, episode).invalid_tool_calls == 1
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
        ("Result </tool_call>", 1),
    ],
)
def test_tool_marker_detection_respects_tag_name(content: str, invalid: int) -> None:
    reply = {"choices": [{"message": {"content": content}}]}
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
def test_malformed_text_keeps_sibling_tool_attempts(field: str, value: object) -> None:
    reply = _tool_reply()
    reply["choices"][0]["message"][field] = value
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    model = VllmChatModel("http://local/v1", "base", False, client=client)
    config, seed, case, settings = _case_and_settings()
    episode = run_episode(config, case, seed, model, settings, "draft", "bad-text-call")
    assert episode.status == "error"
    assert len(episode.actions) == 2
    assert episode.actions[0].tool == "update_record"
    assert score_episode(config, case, episode).invalid_tool_calls == 1
    assert not score_episode(config, case, episode).task_success
    assert model.raw_turns == [reply]
