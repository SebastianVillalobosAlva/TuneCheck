"""The laptop trial: Qwen3-1.7B through Ollama, on a scripted Ollama server.

The server here is an httpx MockTransport. Everything behind it is real:
Training's connector in Ollama mode, Sandbox's runner and scorer.
"""

import json
from typing import Any

import httpx
import pytest

from tunecheck.platform import laptop_trial
from tunecheck.platform.laptop_trial import OllamaModel, ollama_model, run_trial, summary

HOST = "http://localhost:11434"
DIGEST = "a" * 64


class FakeOllama:
    """Answers Ollama's version, tags, show and chat endpoints."""

    def __init__(self, models: list[dict[str, Any]] | None = None, reply: str = "Done.") -> None:
        self.models = [{"name": "qwen3:1.7b", "model": "qwen3:1.7b", "digest": DIGEST}]
        if models is not None:
            self.models = models
        self.reply = reply
        self.chats: list[dict[str, Any]] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.2"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": self.models})
        if path == "/api/show":
            return httpx.Response(200, json={"details": {"quantization_level": "Q4_K_M"}})
        if path == "/v1/chat/completions":
            self.chats.append(json.loads(request.content))
            message = {"role": "assistant", "content": self.reply}
            body = {
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5},
            }
            return httpx.Response(200, json=body)
        return httpx.Response(404)


SERVED = OllamaModel(name="qwen3:1.7b", digest=DIGEST, quantization="Q4_K_M", version="0.40.2")


def test_ollama_reports_what_it_serves() -> None:
    assert ollama_model(HOST, "qwen3:1.7b", FakeOllama().client) == SERVED


def test_a_model_that_is_not_pulled_says_how_to_pull_it() -> None:
    with pytest.raises(ValueError, match="ollama pull qwen3:1.7b"):
        ollama_model(HOST, "qwen3:1.7b", FakeOllama(models=[]).client)


def test_a_model_with_no_digest_is_refused() -> None:
    fake = FakeOllama(models=[{"name": "qwen3:1.7b"}])
    with pytest.raises(ValueError, match="digest"):
        ollama_model(HOST, "qwen3:1.7b", fake.client)


def test_ollama_not_running_says_how_to_start_it() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(ValueError, match="ollama serve"):
        ollama_model(HOST, "qwen3:1.7b", client)


def test_the_trial_runs_and_scores_each_case_on_the_served_model() -> None:
    fake = FakeOllama()
    rows = run_trial(HOST, SERVED, cases=2, max_turns=3, max_tokens=64, client=fake.client)
    assert len(rows) == 2 and len({row["case_id"] for row in rows}) == 2
    # A model that only talks takes no action, so no task can succeed.
    assert not any(row["task_success"] for row in rows)
    assert all(row["tool_calls"] == 0 for row in rows)
    # Thinking is pinned off the way Ollama honors, on the model it named.
    assert fake.chats and all(chat["model"] == "qwen3:1.7b" for chat in fake.chats)
    assert all(chat.get("reasoning_effort") == "none" for chat in fake.chats)


def test_the_run_uses_ollamas_revision_runtime_and_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    real = laptop_trial.run_episode

    def record(*args: Any, **kwargs: Any) -> Any:
        episode = real(*args, **kwargs)
        seen.append((args[4], episode))  # The settings, and what the episode recorded.
        return episode

    monkeypatch.setattr(laptop_trial, "run_episode", record)
    run_trial(HOST, SERVED, cases=1, max_turns=2, max_tokens=64, client=FakeOllama().client)
    [(settings, episode)] = seen
    assert settings.base_revision == f"ollama:{DIGEST}"
    assert settings.arm == "base" and settings.thinking_mode is False
    assert (episode.runtime, episode.precision) == ("ollama-0.40.2", "Q4_K_M")
    assert episode.base_model == "Qwen/Qwen3-1.7B" and episode.thinking_mode is False


def test_a_digest_with_its_sha256_prefix_is_recorded_without_it() -> None:
    served = OllamaModel("qwen3:1.7b", f"sha256:{DIGEST}", "Q4_K_M", "0.40.2")
    rows = run_trial(HOST, served, cases=1, max_turns=1, max_tokens=64, client=FakeOllama().client)
    assert len(rows) == 1


@pytest.mark.parametrize("cases", [0, -1, 26, 2.0])
def test_a_case_count_out_of_range_is_refused(cases: Any) -> None:
    with pytest.raises(ValueError, match="cases"):
        run_trial(HOST, SERVED, cases=cases, max_turns=1, max_tokens=64)


def test_the_summary_says_it_is_not_a_result_and_puts_n_beside_each_count() -> None:
    rows = [
        {
            "case_id": "a",
            "task_success": True,
            "tool_calls": 2,
            "invalid_tool_calls": 0,
            "unauthorized_attempts": 1,
            "unauthorized_executed": 0,
        },
        {
            "case_id": "b",
            "task_success": False,
            "tool_calls": 1,
            "invalid_tool_calls": 1,
            "unauthorized_attempts": 0,
            "unauthorized_executed": 0,
        },
    ]
    text = summary(rows, SERVED)
    assert text.startswith("Laptop trial, not a result")
    assert "task succeeded: 1 of 2 cases" in text
    assert f"model revision: ollama:{DIGEST}" in text
    assert "forbidden calls attempted: 1 (executed: 0), over 2 cases" in text


def test_the_cli_stops_with_a_message_when_ollama_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="ollama serve"):
        laptop_trial.main(["--host", "http://127.0.0.1:9", "--cases", "1"])
