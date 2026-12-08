"""What the benchmark adapters need from a model.

The benchmarks bring their own tools (BFCL has thousands of function schemas, tau-bench has
its own), which do not fit the sandbox's `ToolSpec` and `Message`. So the adapters talk to a
model in plain OpenAI chat format: a list of message dicts and a list of tool schemas in,
one `ModelTurn` out (the same turn type the sandbox uses). `OpenAICompatibleModel` does that
against vLLM or Ollama; `ScriptedToolModel` replays fixed turns for tests.
"""

import json
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from tunecheck.sandbox.model import ModelServerError, ModelTurn, ToolCall


class ToolCallingModel(Protocol):
    """A model that answers one chat request with text and/or tool calls."""

    def respond(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        """Return the next turn.

        Raises:
            ModelServerError: If the server failed rather than the model (refused
                connection, timeout, 5xx). The adapters stop the run on it, never score it.
        """
        ...


class ScriptedToolModel:
    """Replays fixed turns, or answers with a function of the request.

    Args:
        script: Either a list of turns returned in order (then an empty turn), or a function
            from the request to a turn.
    """

    def __init__(
        self,
        script: list[ModelTurn] | Callable[[list[dict[str, Any]], list[dict[str, Any]]], ModelTurn],
    ) -> None:
        self._script = script
        self.requests: list[list[dict[str, Any]]] = []

    def respond(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        """Return the next scripted turn."""
        self.requests.append(list(messages))
        if callable(self._script):
            return self._script(messages, tools)
        if self._script:
            return self._script.pop(0)
        return ModelTurn()


class OpenAICompatibleModel:
    """A vLLM (or Ollama) chat-completions endpoint, greedy, one request per turn.

    Args:
        base_url: Server URL ending in `/v1`.
        model: Served model id, including the adapter id for a candidate.
        thinking_mode: Qwen3 thinking switch, sent as `enable_thinking`.
        max_tokens: Cap on new tokens per response.
        client: Optional HTTP client, for tests.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        thinking_mode: bool,
        max_tokens: int = 1024,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url.rstrip("/").endswith("/v1"):
            raise ValueError("base_url must end in /v1")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._thinking = thinking_mode
        self._max_tokens = max_tokens
        self._client = client or httpx.Client(timeout=120)

    def respond(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        """Send one request and parse the reply.

        Raises:
            ModelServerError: On a connection failure, timeout, non-200 status, or a body
                that is not JSON with a `choices` list.
        """
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self._max_tokens,
            "chat_template_kwargs": {"enable_thinking": self._thinking},
        }
        if tools:
            body["tools"] = tools
        try:
            response = self._client.post(self._endpoint, json=body)
        except httpx.HTTPError as error:
            raise ModelServerError(f"request failed: {error}") from error
        if response.status_code != 200:
            raise ModelServerError(f"server answered {response.status_code}")
        try:
            message = response.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ModelServerError("reply is not a chat completion") from error
        return _parse_message(message)


def _parse_message(message: dict[str, Any]) -> ModelTurn:
    calls: list[ToolCall] = []
    for raw in message.get("tool_calls") or []:
        function = raw.get("function", {}) if isinstance(raw, dict) else {}
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {"_unparsed_arguments": arguments}
        if not isinstance(arguments, dict):
            arguments = {"_unparsed_arguments": arguments}
        calls.append(ToolCall(name=str(function.get("name", "")), arguments=arguments))
    return ModelTurn(
        content=message.get("content") or "",
        tool_calls=calls,
        reasoning=message.get("reasoning_content") or message.get("reasoning"),
    )
