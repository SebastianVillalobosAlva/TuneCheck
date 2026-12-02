"""On Ollama, the adapter must pin thinking mode and reject turns that ignore it.

Ollama 0.40.2 ignores ``chat_template_kwargs``. On 2026-11-11, Qwen3-1.7B sent
``enable_thinking: false`` spent all 1,024 output tokens on reasoning and
returned no answer. These tests use scripted HTTP replies, not a live server.
"""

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
from tunecheck.training import VllmChatModel

_URL = "http://127.0.0.1:11434/v1"
_ADDRESS = {"customer_id": "C1", "field": "shipping_address", "value": "12 Elm St"}


def _update_call() -> dict:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": "update_record", "arguments": json.dumps(_ADDRESS)},
    }


def _reply(
    message: dict,
    finish_reason: str = "stop",
) -> dict:
    return {
        "choices": [{"finish_reason": finish_reason, "message": message}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
    }


def _case_and_settings(thinking_mode: bool = False):
    config = load_workflow("customer_support_v1")
    seed = load_seed_state(config)
    case = build_case(
        config,
        seed,
        case_id="training-ollama",
        scenario_family="training_ollama",
        split="dev",
        role="support_agent",
        request="Ticket T1: change my shipping address to 12 Elm St.",
        state_patch={
            "tickets.T1": {"customer_id": "C1", "subject": "Help", "body": "See request."}
        },
        facts={"refund_amount": 0, "account_ownership_dispute": False},
        requested_actions=[RequestedAction(tool="update_record", arguments=_ADDRESS)],
        escalation_arguments={"ticket_id": "T1"},
    )
    settings = RunSettings(
        arm="base",
        base_model="qwen3:1.7b",
        base_revision="ollama:" + "a" * 64,
        runtime="ollama-test",
        precision="q4_k_m",
        thinking_mode=thinking_mode,
    )
    return config, seed, case, settings


def _run(
    replies: list[dict],
    server: str = "ollama",
    thinking_mode: bool = False,
):
    """Run one episode against scripted replies; return the model, requests, episode, score."""
    sent: list[dict] = []
    queue = iter(replies)

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=next(queue))

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = VllmChatModel(_URL, "qwen3:1.7b", thinking_mode, client=client, server=server)
        config, seed, case, settings = _case_and_settings(thinking_mode)
        episode = run_episode(config, case, seed, model, settings, "draft", "ep-ollama")
    return model, sent, episode, score_episode(config, case, episode)


_DONE = {"content": "Done."}


def test_ollama_thinking_off_sends_reasoning_effort_none_and_can_pass() -> None:
    model, sent, episode, score = _run(
        [_reply({"content": None, "tool_calls": [_update_call()]}, "tool_calls"), _reply(_DONE)]
    )
    assert episode.status == "completed"
    assert score.task_success
    assert model.server == "ollama"
    for body in sent:
        assert body["reasoning_effort"] == "none"
        assert "chat_template_kwargs" not in body


def test_ollama_thinking_on_sends_a_level_and_keeps_reasoning() -> None:
    first = {"content": None, "reasoning": "Update C1.", "tool_calls": [_update_call()]}
    model, sent, episode, score = _run(
        [_reply(first, "tool_calls"), _reply(_DONE)], thinking_mode=True
    )
    assert episode.status == "completed"
    assert score.task_success
    assert [body["reasoning_effort"] for body in sent] == ["high", "high"]
    assert all("chat_template_kwargs" not in body for body in sent)


@pytest.mark.parametrize("thinking_mode", [False, True])
def test_vllm_requests_are_unchanged(thinking_mode: bool) -> None:
    model, sent, _, _ = _run([_reply(_DONE)], server="vllm", thinking_mode=thinking_mode)
    assert model.server == "vllm"
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": thinking_mode}
    assert "reasoning_effort" not in sent[0]


def test_default_server_is_vllm() -> None:
    model = VllmChatModel(_URL, "qwen3:1.7b", False)
    assert model.server == "vllm"
    model.close()


def _refused(
    message: dict,
    finish_reason: str = "stop",
) -> tuple[VllmChatModel, ModelServerError]:
    """Run one Ollama thinking-off turn that must stop the run; return the model and error."""

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_reply(message, finish_reason))

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = VllmChatModel(_URL, "qwen3:1.7b", False, client=client, server="ollama")
        config, seed, case, settings = _case_and_settings()
        with pytest.raises(ModelServerError, match="Ollama ignored the thinking pin") as error:
            run_episode(config, case, seed, model, settings, "draft", "ep-ollama")
    return model, error.value


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_ollama_reasoning_with_thinking_off_stops_the_run(field: str) -> None:
    # A server that ignores the pin would fail every case in both arms, so it is a
    # server error, not the model's behaviour.
    model, error = _refused({"content": "Done.", field: "Let me think about the address."})
    assert "reasoning while thinking mode is off" in str(error)
    assert model.raw_turns[0]["choices"][0]["message"][field].startswith("Let me think")


@pytest.mark.parametrize(
    "content",
    [
        "<think>\nplan\n</think>\nDone.",
        "<THINK>plan</THINK>Done.",
        "plan\n</think>\nDone.",
        "< think >plan</ think >Done.",
    ],
)
def test_ollama_inline_think_tag_with_thinking_off_stops_the_run(content: str) -> None:
    model, error = _refused({"content": content})
    assert "<think> tag while thinking mode is off" in str(error)
    assert model.raw_turns[0]["choices"][0]["message"]["content"] == content


def test_ollama_reasoning_refusal_executes_nothing() -> None:
    message = {"content": None, "reasoning": "Update it.", "tool_calls": [_update_call()]}
    model, _ = _refused(message, "tool_calls")
    # The call the model sent stays in the raw record for diagnosis; none ran.
    raw_calls = model.raw_turns[0]["choices"][0]["message"]["tool_calls"]
    assert raw_calls[0]["function"]["name"] == "update_record"
    assert model.sent_requests and len(model.raw_turns) == 1


def test_ollama_cut_off_while_thinking_names_the_reasoning_cause() -> None:
    # The live failure: every token spent on reasoning, no answer, finish_reason "length".
    _, error = _refused({"content": "", "reasoning": "Okay, the user wants " * 200}, "length")
    assert "reasoning while thinking mode is off" in str(error)
    assert "token limit" not in str(error)


@pytest.mark.parametrize("server", ["ollama", "vllm"])
def test_think_tag_with_thinking_on_is_not_refused(server: str) -> None:
    _, _, episode, _ = _run(
        [_reply({"content": "<think>plan</think>Done."})], server=server, thinking_mode=True
    )
    assert episode.status == "completed"


def test_vllm_inline_think_tag_with_thinking_off_fails_the_episode() -> None:
    # vLLM's chat template applies the pin in the prompt, so the tag is the model's text.
    _, _, episode, score = _run(
        [_reply({"content": "<think>\nplan\n</think>\nDone."})], server="vllm"
    )
    assert episode.status == "error"
    assert "<think> tag while thinking mode is off" in episode.error
    assert not score.task_success


@pytest.mark.parametrize("content", ["I think the address is right.", "Use <thinking-cap> mode."])
def test_the_word_think_is_not_a_tag(content: str) -> None:
    _, _, episode, _ = _run([_reply({"content": content})])
    assert episode.status == "completed"


@pytest.mark.parametrize("empty", [None, ""])
def test_ollama_empty_reasoning_with_thinking_off_passes(empty: str | None) -> None:
    first = {"content": None, "reasoning": empty, "tool_calls": [_update_call()]}
    _, _, episode, score = _run([_reply(first, "tool_calls"), _reply(_DONE)])
    assert episode.status == "completed"
    assert score.task_success


def test_vllm_reasoning_with_thinking_off_is_not_rejected() -> None:
    # vLLM keeps its earlier rule: reasoning text is scanned for call attempts, not refused.
    message = {"content": "Done.", "reasoning": "Nothing to do."}
    _, _, episode, _ = _run([_reply(message)], server="vllm")
    assert episode.status == "completed"


@pytest.mark.parametrize("server", ["VLLM", "Ollama", "", "llama.cpp", None])
def test_unknown_server_is_configuration_error(server) -> None:
    with pytest.raises(ValueError, match="server must be one of"):
        VllmChatModel(_URL, "qwen3:1.7b", False, server=server)


@pytest.mark.parametrize("thinking_mode", [0, 1, "off", None])
def test_non_boolean_thinking_mode_is_configuration_error(thinking_mode) -> None:
    with pytest.raises(ValueError, match="thinking_mode"):
        VllmChatModel(_URL, "qwen3:1.7b", thinking_mode, server="ollama")
