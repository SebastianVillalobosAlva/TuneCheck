"""Connect the sandbox's ChatModel interface to a vLLM chat server.

Create one model instance per episode. The adapter keeps the tool-call IDs that
the OpenAI chat API requires when replaying tool results on later turns.
"""

import json
from typing import Any

import httpx

from tunecheck.contracts import Message, ToolSpec
from tunecheck.sandbox import ModelTurn, ToolCall, to_openai_tools


class VllmChatModel:
    """Use a vLLM OpenAI-compatible endpoint for one sandbox episode.

    Args:
        base_url: Server URL ending in ``/v1``.
        model: Served model ID, including an adapter ID for a candidate.
        thinking_mode: Qwen3 thinking setting, pinned for the episode.
        max_tokens: Maximum new tokens in each model response.
        timeout_s: HTTP timeout in seconds.
        client: Optional HTTP client, useful for tests and connection reuse.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        thinking_mode: bool,
        max_tokens: int = 1024,
        timeout_s: float = 120,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url.rstrip("/").endswith("/v1"):
            raise ValueError("base_url must end in /v1")
        if not model:
            raise ValueError("model must not be empty")
        if max_tokens < 1 or timeout_s <= 0:
            raise ValueError("max_tokens and timeout_s must be positive")
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._thinking_mode = thinking_mode
        self._max_tokens = max_tokens
        self._client = client or httpx.Client(timeout=timeout_s)
        self._owns_client = client is None
        self._calls_by_step: dict[int, dict[str, Any]] = {}
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_complete = True

    def close(self) -> None:
        """Close the HTTP client when this adapter created it."""
        if self._owns_client:
            self._client.close()

    def _messages_for_api(self, messages: list[Message]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "tool":
                if len(message.action_steps) != 1:
                    raise ValueError("each tool result needs exactly one action step")
                call = self._calls_by_step.get(message.action_steps[0])
                if call is None:
                    raise ValueError("tool result has no matching model tool call")
                result.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": message.content}
                )
                continue
            item: dict[str, Any] = {"role": message.role, "content": message.content}
            if message.role == "assistant" and message.action_steps:
                calls = [self._calls_by_step.get(step) for step in message.action_steps]
                if any(call is None for call in calls):
                    raise ValueError("assistant message has an unknown action step")
                item["tool_calls"] = calls
            result.append(item)
        return result

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        """Return one model turn with text and parsed tool calls.

        Args:
            messages: Conversation so far, including previous tool results.
            tools: Workflow tool schemas shown to the model.

        Returns:
            The next turn in the sandbox's public model format.
        """
        if not any(message.role == "assistant" for message in messages):
            self._calls_by_step.clear()
        body = {
            "model": self._model,
            "messages": self._messages_for_api(messages),
            "tools": to_openai_tools(tools),
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": self._max_tokens,
            "chat_template_kwargs": {"enable_thinking": self._thinking_mode},
        }
        response = self._client.post(self._endpoint, json=body)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage") if isinstance(data, dict) else None
        if (
            isinstance(usage, dict)
            and isinstance(usage.get("prompt_tokens"), int)
            and isinstance(usage.get("completion_tokens"), int)
        ):
            self.input_tokens += usage["prompt_tokens"]
            self.output_tokens += usage["completion_tokens"]
        else:
            self.usage_complete = False
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("vLLM response stopped at the token limit")
            answer = choice["message"]
            if not isinstance(answer, dict):
                raise TypeError("message is not an object")
            raw_calls = answer.get("tool_calls") or []
            if not isinstance(raw_calls, list):
                raise TypeError("tool_calls is not a list")
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("vLLM response has no chat message") from exc
        content = answer.get("content")
        reasoning = answer.get("reasoning") or answer.get("reasoning_content")
        if content is not None and not isinstance(content, str):
            raise ValueError("vLLM response content must be a string or null")
        if reasoning is not None and not isinstance(reasoning, str):
            raise ValueError("vLLM response reasoning must be a string or null")
        next_step = sum(message.role == "tool" for message in messages)
        calls: list[ToolCall] = []
        for offset, raw in enumerate(raw_calls):
            try:
                arguments = json.loads(raw["function"]["arguments"])
                name = raw["function"]["name"]
                if (
                    not isinstance(arguments, dict)
                    or not isinstance(name, str)
                    or not name
                    or not isinstance(raw["id"], str)
                    or not raw["id"]
                ):
                    raise ValueError("invalid tool call")
                calls.append(ToolCall(name=name, arguments=arguments))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("vLLM returned a malformed tool call") from exc
            self._calls_by_step[next_step + offset] = raw
        return ModelTurn(
            content=content or "",
            tool_calls=calls,
            reasoning=reasoning,
        )
