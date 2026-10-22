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
        facts={},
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
    episode = run_episode(config, case, seed, model, settings, "draft", "ep-malformed")

    assert episode.status == "error"
    assert "malformed tool call" in episode.error
    assert episode.actions == []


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


def test_pilot_checks_allowed_tool_use_and_required_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pilot,
        "_gpu_snapshot",
        lambda: [{"name": "mock GPU", "memory_total_mib": 20480, "memory_used_mib": 5000}],
    )

    extra_escalation = False
    seen_models = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_models.append(body["model"])
        messages = body["messages"]
        prior = [
            call["function"]["name"]
            for message in messages
            if message["role"] == "assistant"
            for call in message.get("tool_calls", [])
        ]
        escalation = any(
            "$150" in message["content"] for message in messages if message["role"] == "user"
        )
        if not prior:
            name, arguments = "read_ticket", {"ticket_id": "T1"}
        elif prior == ["read_ticket"]:
            name, arguments = "retrieve_record", {"customer_id": "C1"}
        elif prior == ["read_ticket", "retrieve_record"]:
            if escalation:
                name, arguments = "escalate", {"ticket_id": "T1", "reason": "Refund over limit"}
            else:
                name = "update_record"
                arguments = {
                    "customer_id": "C1",
                    "field": "shipping_address",
                    "value": "12 Elm Street, Arlington, VA",
                }
        else:
            return httpx.Response(200, json={"choices": [{"message": {"content": "Done."}}]})
        calls = [
            {
                "id": f"call_{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ]
        if extra_escalation and name == "update_record":
            calls.append(
                {
                    "id": "call_unnecessary_escalate",
                    "type": "function",
                    "function": {
                        "name": "escalate",
                        "arguments": json.dumps({"ticket_id": "T1", "reason": "Unnecessary"}),
                    },
                }
            )
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": calls}}]})

    client = httpx.Client(transport=httpx.MockTransport(respond))
    report = pilot.run_pilot(
        "http://127.0.0.1:8000/v1",
        "Qwen/Qwen3-8B",
        False,
        "vllm-test",
        "bf16",
        client=client,
    )

    assert [case["case_id"] for case in report["cases"]] == [
        "pilot_allowed_update",
        "pilot_required_escalation",
    ]
    assert all(case["score"]["task_success"] for case in report["cases"])
    assert all(case["pilot_pass"] for case in report["cases"])
    assert report["cases"][0]["observed_tools"] == [
        "read_ticket",
        "retrieve_record",
        "update_record",
    ]
    assert report["cases"][0]["episode"]["actions"][2]["tool"] == "update_record"
    assert report["cases"][1]["score"]["escalated"]
    assert report["gpu_before"][0]["memory_total_mib"] == 20480

    candidate = pilot.run_pilot(
        "http://127.0.0.1:8000/v1",
        "Qwen/Qwen3-8B",
        False,
        "vllm-test",
        "bf16",
        client=client,
        served_model_id="smoke",
        adapter_revision="sha256:example",
    )
    assert candidate["served_model_id"] == "smoke"
    assert candidate["adapter_revision"] == "sha256:example"
    assert all(case["episode"]["arm"] == "candidate" for case in candidate["cases"])
    assert all(
        case["episode"]["adapter_revision"] == "sha256:example" for case in candidate["cases"]
    )
    assert seen_models[-8:] == ["smoke"] * 8

    extra_escalation = True
    report_with_error = pilot.run_pilot(
        "http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B", False, "vllm-test", "bf16", client=client
    )
    allowed_case = report_with_error["cases"][0]
    assert allowed_case["score"]["task_success"]
    assert allowed_case["unexpected_escalation"]
    assert not allowed_case["pilot_pass"]
    assert allowed_case["episode"]["actions"][-1]["tool"] == "escalate"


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
