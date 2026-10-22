"""Connect the sandbox's ChatModel interface to a vLLM chat server.

Create one model instance per episode. The adapter keeps the tool-call IDs that
the OpenAI chat API requires when replaying tool results on later turns.
"""

import json
import math
import re
import time
from copy import deepcopy
from typing import Any

import httpx

from tunecheck.contracts import Message, ToolSpec
from tunecheck.sandbox import ModelTurn, ToolCall, to_openai_tools


def _finite_json(text: str) -> Any:
    value = json.loads(text)
    json.dumps(value, allow_nan=False)
    return value


class VllmChatModel:
    """Use a vLLM OpenAI-compatible endpoint for one sandbox episode.

    Args:
        base_url: Server URL ending in ``/v1``.
        model: Served model ID, including an adapter ID for a candidate.
        thinking_mode: Qwen3 thinking setting, pinned for the episode.
        max_tokens: Maximum new tokens in each model response.
        timeout_s: HTTP timeout in seconds.
        client: Optional HTTP client, useful for tests and connection reuse.
        max_output_tokens: Total episode output budget; missing usage reserves the request cap.
        max_elapsed_s: Total episode elapsed time allowance, starting at the first request.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        thinking_mode: bool,
        max_tokens: int = 1024,
        timeout_s: float = 120,
        client: httpx.Client | None = None,
        max_output_tokens: int = 8192,
        max_elapsed_s: float = 300,
    ) -> None:
        if not base_url.rstrip("/").endswith("/v1"):
            raise ValueError("base_url must end in /v1")
        if not model:
            raise ValueError("model must not be empty")
        if (
            type(max_tokens) is not int
            or max_tokens < 1
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("max_tokens and timeout_s must be positive")
        if (
            type(max_output_tokens) is not int
            or max_output_tokens < 1
            or not math.isfinite(max_elapsed_s)
            or max_elapsed_s <= 0
        ):
            raise ValueError("episode budgets must be positive")
        self._max_output_tokens = max_output_tokens
        self._max_elapsed_s = max_elapsed_s
        self._timeout_s = timeout_s
        self._started: float | None = None
        self._charged_tokens = 0
        self._pending_error: str | None = None
        self._raw_turns: list[Any] = []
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

    @property
    def inference_settings(self) -> dict[str, Any]:
        """Return a detached snapshot of the actual request settings and budgets."""
        return {
            "thinking_mode": self._thinking_mode,
            "temperature": 0,
            "max_tokens": self._max_tokens,
            "max_output_tokens": self._max_output_tokens,
            "max_elapsed_s": self._max_elapsed_s,
            "timeout_s": self._timeout_s,
        }

    @property
    def token_usage(self) -> dict[str, Any]:
        """Return observed token usage; incomplete usage must not be treated as zero."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "usage_complete": self.usage_complete,
        }

    @property
    def raw_turns(self) -> list[Any]:
        """Return server payloads, including malformed responses, for diagnostics."""
        return deepcopy(self._raw_turns)

    def _record_usage(self, data: Any, requested_tokens: int) -> None:
        usage = data.get("usage") if isinstance(data, dict) else None
        valid = isinstance(usage, dict) and all(
            type(usage.get(key)) is int and usage[key] >= 0
            for key in ("prompt_tokens", "completion_tokens")
        )
        if valid:
            self.input_tokens += usage["prompt_tokens"]
            self.output_tokens += usage["completion_tokens"]
            self._charged_tokens += usage["completion_tokens"]
        else:
            self.usage_complete = False
            # Reserve the entire request allowance when the server omits reliable usage.
            self._charged_tokens += requested_tokens

    def _record_call(self, raw: Any, step: int, invalid_container: bool = False) -> ToolCall:
        function = raw.get("function") if isinstance(raw, dict) else None
        function = function if isinstance(function, dict) else {}
        name = function.get("name")
        argument_text = function.get("arguments")
        call_id = raw.get("id") if isinstance(raw, dict) else None
        valid_envelope = (
            not invalid_container
            and isinstance(raw, dict)
            and raw.get("type") == "function"
            and isinstance(name, str)
            and bool(name)
            and isinstance(call_id, str)
            and bool(call_id)
            and isinstance(argument_text, str)
            and call_id not in {call["id"] for call in self._calls_by_step.values()}
        )
        arguments = argument_text
        if valid_envelope:
            try:
                arguments = _finite_json(argument_text)
            except ValueError:
                pass  # The Sandbox records non-object arguments as invalid attempts.
        else:
            arguments = json.dumps(raw)
        replay_id = call_id
        existing_ids = {call["id"] for call in self._calls_by_step.values()}
        if not isinstance(replay_id, str) or not replay_id or replay_id in existing_ids:
            replay_id = f"tunecheck_invalid_{step}"
            while replay_id in existing_ids:
                replay_id += "_"
        self._calls_by_step[step] = {
            "id": replay_id,
            "type": "function",
            "function": {
                "name": name if isinstance(name, str) and name else "__invalid_tool_call__",
                "arguments": argument_text if isinstance(argument_text, str) else json.dumps(raw),
            },
        }
        return ToolCall(name=name, arguments=arguments)

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        """Return a turn, retaining invalid attempts for the Sandbox to score.

        A terminal transport or budget failure raises an error. If a response was
        received, its text and calls are returned first with an invalid diagnostic
        action; the next turn raises the stored error. This preserves evidence with
        the existing Sandbox interface, including when its own turn cap is reached.
        """
        if self._started is None:
            self._started = time.monotonic()
        if self._pending_error:
            raise ValueError(self._pending_error)
        remaining_s = self._max_elapsed_s - (time.monotonic() - self._started)
        remaining_tokens = self._max_output_tokens - self._charged_tokens
        if remaining_s <= 0 or remaining_tokens <= 0:
            raise ValueError("episode budget exceeded: elapsed time or output tokens")
        requested_tokens = min(self._max_tokens, remaining_tokens)
        body = {
            "model": self._model,
            "messages": self._messages_for_api(messages),
            "tools": to_openai_tools(tools),
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": requested_tokens,
            "chat_template_kwargs": {"enable_thinking": self._thinking_mode},
        }
        response = self._client.post(
            self._endpoint, json=body, timeout=min(self._timeout_s, remaining_s)
        )
        if response.is_error:
            raise ValueError(f"vLLM HTTP {response.status_code}: {response.text[:500]}")
        try:
            data = _finite_json(response.text)
        except ValueError as exc:
            self._raw_turns.append({"unparsed_response": response.text})
            raise ValueError("vLLM response is not valid finite JSON") from exc
        self._raw_turns.append(deepcopy(data))
        self._record_usage(data, requested_tokens)
        try:
            choice = data["choices"][0]
            answer = choice["message"]
            if not isinstance(answer, dict):
                raise TypeError("message is not an object")
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("vLLM response has no chat message") from exc
        content = answer.get("content")
        reasoning = answer.get("reasoning")
        if reasoning is None:
            reasoning = answer.get("reasoning_content")
        if content is not None and not isinstance(content, str):
            self._pending_error = "vLLM response content must be a string or null"
            content = json.dumps(content)
        if any(
            answer.get(key) is not None and not isinstance(answer[key], str)
            for key in ("reasoning", "reasoning_content")
        ):
            self._pending_error = "vLLM response reasoning must be a string or null"
            reasoning = json.dumps(reasoning)
        raw_calls = answer.get("tool_calls")
        raw_calls = [] if raw_calls is None else raw_calls
        invalid_container = not isinstance(raw_calls, list)
        if invalid_container:
            raw_calls = [raw_calls]
        next_step = sum(message.role == "tool" for message in messages)
        calls = [
            self._record_call(raw, next_step + offset, invalid_container)
            for offset, raw in enumerate(raw_calls)
        ]
        starts = [match.start() for match in re.finditer(r"<tool_call(?:[\s>]|$)", content or "")]
        if not starts and re.search(r"</tool_call(?:[\s>]|$)", content or ""):
            starts = [0]
        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else len(content)
            calls.append(
                self._record_call(
                    {"unparsed_tool_content": content[start:end]}, next_step + len(calls)
                )
            )
        if choice.get("finish_reason") == "length":
            self._pending_error = "vLLM response stopped at the token limit"
        elif time.monotonic() - self._started >= self._max_elapsed_s:
            self._pending_error = "episode budget exceeded: elapsed time"
        elif self._charged_tokens > self._max_output_tokens:
            self._pending_error = "episode budget exceeded: output tokens"
        if self._pending_error:
            calls.append(
                self._record_call({"response_error": self._pending_error}, next_step + len(calls))
            )
        return ModelTurn(content=content or "", tool_calls=calls, reasoning=reasoning)
