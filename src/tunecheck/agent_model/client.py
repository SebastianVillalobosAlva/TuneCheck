"""One client for the agents' self-hosted model (decision 0009).

The agents' model is Gemma 4 E4B (or Phi-4-mini), served by vLLM or Ollama. Both serve
POST <base_url>/chat/completions with tool calls, so one client covers every agent. Each
section wraps it thinly: it maps `ModelTurn` to its own turn type and names its own error
class and environment prefix (`tunecheck.audit.openai_auditor`,
`tunecheck.sandbox.openai_builder`). An agent with no wrapper yet can use `OpenAIChatClient`
and `chat_client_from_env` directly.

What it does with each turn:
- Sends the agent's messages and tools in the server's format, at temperature 0.
- Returns the text, the tool calls, and the token counts the server reported. A count the
  server leaves out is None, never 0, so the agent's loop stops and records why.
- Tool-call arguments: empty arguments are read as {}. Arguments that are not a JSON object
  reach the agent's loop as sent, and its tools answer the model with an error it can
  correct. In the history it sends back, such a call's arguments are replayed as "{}",
  because both servers parse replayed arguments and refuse anything that is not a JSON
  object, which would end the run on the next turn.
- An answer that cannot be used as a turn becomes a turn with `problem` set, and the
  caller's loop stops with that reason, so the result is a recorded stop, not a lost run: a
  reply cut off at the output limit (`finish_reason` "length"); a 400 saying the
  conversation no longer fits the server's context window (vLLM); or a turn whose prompt is
  reported as no longer than the previous turn's, which means the server cut the
  conversation to fit its window (Ollama does that silently). Each turn repeats the whole
  conversation and adds to it, so its prompt must grow. The client checks each turn against
  its longest matching recent message history, even if another conversation ran in between.
  Histories that start identically need separate clients to distinguish their token counts.
- Names itself "<model>@<revision>, <quantization>", so a report or draft says exactly what
  was configured to run (hard rule 8). The client does not ask the server to confirm it.

A transport error, a timeout, a 5xx, or a reply with no message object raises the client's
`server_error` class (`ModelServerError`, or a subclass a wrapper names), which stops the
caller's run. Any other 4xx is a configuration mistake (a wrong URL, model or key) and
raises ValueError. A reply with no text and no tool calls is a turn like any other.

The client sets no step or token budget. The caller's loop owns those caps and passes them
in; `max_output_tokens` only limits one reply.
"""

import json
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_OUTPUT_TOKENS = 4096
# Words vLLM and other OpenAI-compatible servers use in a 400 for a conversation that no
# longer fits the context window.
_CONTEXT_ERROR = re.compile(r"context length|context window|max_model_len|maximum context", re.I)
_ERROR_BODY_CHARS = 500
_MAX_RECENT_PROMPTS = 32


class ModelServerError(RuntimeError):
    """The agents' model server failed or sent no usable reply. It stops the caller's run."""


@dataclass(frozen=True)
class ModelCall:
    """One tool call the model made, as the model sent it."""

    call_id: Any
    name: Any
    arguments: Any = field(default_factory=dict)


@dataclass(frozen=True)
class ModelTurn:
    """One model response: text, tool calls, the tokens the request used, and any problem.

    A token count the server did not report is None, never 0. `problem` is set when the
    server answered but its reply cannot be used as a turn (see the module docstring).
    """

    text: str = ""
    calls: tuple[ModelCall, ...] = ()
    input_tokens: int | None = None
    output_tokens: int | None = None
    problem: str | None = None


def new_http_client(
    timeout_s: float,
) -> httpx.Client:
    """The HTTP client for one model client. A function, so tests can replace it."""
    return httpx.Client(timeout=timeout_s)


def _tool_specs(
    tools: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The agent's tools in the server's function-calling format."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }
        for tool in tools
    ]


def _replayed_arguments(
    arguments: Any,
) -> str:
    """A call's arguments as the history sends them back: always a JSON object."""
    return json.dumps(dict(arguments)) if isinstance(arguments, Mapping) else "{}"


def _wire_message(
    message: Mapping[str, Any],
) -> dict[str, Any]:
    """One agent message in the server's format."""
    role = message["role"]
    if role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message["tool_call_id"],
            "content": message["content"],
        }
    wire: dict[str, Any] = {"role": role, "content": message.get("content") or ""}
    calls = message.get("tool_calls") or []
    if role == "assistant" and calls:
        wire["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": _replayed_arguments(call["arguments"]),
                },
            }
            for call in calls
        ]
    return wire


def _arguments(
    raw: Any,
) -> Any:
    """A call's arguments as an object, {} if empty, or as the model sent them otherwise."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _calls(
    message: Mapping[str, Any],
) -> tuple[ModelCall, ...]:
    """The reply's tool calls, as the model sent them. The caller's loop checks them."""
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") if isinstance(call, Mapping) else None
        function = function if isinstance(function, Mapping) else {}
        calls.append(
            ModelCall(
                call_id=call.get("id") if isinstance(call, Mapping) else None,
                name=function.get("name"),
                arguments=_arguments(function.get("arguments")),
            )
        )
    return tuple(calls)


def _count(
    usage: Any,
    key: str,
) -> Any:
    """A token count as the server reported it, or None. Never a made-up 0."""
    return usage.get(key) if isinstance(usage, Mapping) else None


def check_settings(
    base_url: Any,
    model: Any,
    revision: Any,
    quantization: Any,
    timeout_s: Any,
    max_output_tokens: Any,
) -> None:
    """Refuse a setting the client cannot run with, naming it.

    Raises:
        ValueError: If a text setting is empty, the URL has no scheme, the timeout is not
            a finite number above 0, or the output limit is not a whole number of 1 or more.
    """
    values = {"base_url": base_url, "model": model, "revision": revision}
    values["quantization"] = quantization
    bad = sorted(k for k, v in values.items() if not isinstance(v, str) or not v.strip())
    if bad:
        raise ValueError(f"the agents' model needs non-empty {bad}")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
    number = isinstance(timeout_s, int | float) and not isinstance(timeout_s, bool)
    if not number or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"timeout_s must be a finite number above 0, got {timeout_s!r}")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError(
            f"max_output_tokens must be a whole number of at least 1, got {max_output_tokens!r}"
        )


class OpenAIChatClient:
    """The agents' model, served by vLLM or Ollama through the OpenAI chat API.

    Args:
        base_url: The API root, starting with http:// or https://.
        model: The served model id.
        revision: The pinned Hub commit, or the Ollama model digest.
        quantization: How the weights are served, for example "bf16" or "q4_K_M".
        api_key: Sent as a bearer token if given.
        timeout_s: Per-request timeout, in seconds; applied to every request.
        max_output_tokens: The most tokens one reply may write.
        client: An httpx client to use instead of a new one, for tests.
        client_factory: Builds the httpx client from the timeout when `client` is not
            given. A wrapper passes its own module's function, so a test can replace it.

    Raises:
        ValueError: If a setting is empty or malformed, or a limit is out of range.
    """

    server_error: type[ModelServerError] = ModelServerError

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        revision: str,
        quantization: str,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        client: httpx.Client | None = None,
        client_factory: Callable[[float], httpx.Client] = new_http_client,
    ) -> None:
        check_settings(base_url, model, revision, quantization, timeout_s, max_output_tokens)
        self.model = model
        self.name = f"{model}@{revision}, {quantization}"
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.max_output_tokens = max_output_tokens
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or client_factory(self.timeout_s)
        self._recent_prompts: list[tuple[list[dict[str, Any]], int | None]] = []

    def _post(
        self,
        body: dict[str, Any],
    ) -> httpx.Response:
        """Send one request, or raise the server error on a transport error or timeout."""
        url = f"{self.base_url}/chat/completions"
        try:
            return self._client.post(url, json=body, headers=self._headers, timeout=self.timeout_s)
        except httpx.TransportError as exc:
            raise self.server_error(f"{url}: {exc!r}") from exc

    def _shrunk(
        self,
        prompt_tokens: Any,
        wire_messages: list[dict[str, Any]],
    ) -> str | None:
        """Compare with the most specific matching history, including interleaved turns."""
        previous = max(
            (entry for entry in self._recent_prompts if wire_messages[: len(entry[0])] == entry[0]),
            key=lambda entry: len(entry[0]),
            default=None,
        )
        if previous is not None:
            self._recent_prompts.remove(previous)
        count = prompt_tokens if type(prompt_tokens) is int else None
        self._recent_prompts.append((wire_messages, count))
        if len(self._recent_prompts) > _MAX_RECENT_PROMPTS:
            del self._recent_prompts[0]

        if previous is None or count is None:
            return None
        earlier, earlier_tokens = previous
        if (
            len(wire_messages) > len(earlier)
            and earlier_tokens is not None
            and count <= earlier_tokens
        ):
            return (
                f"the server reported {count} prompt tokens, no more than the previous "
                f"turn's {earlier_tokens}, so it likely cut the conversation to fit its context "
                "window"
            )
        return None

    def _turn(
        self,
        response: httpx.Response,
        wire_messages: list[dict[str, Any]],
    ) -> ModelTurn:
        """The turn a 2xx reply holds, with `problem` set if it cannot be used."""
        try:
            reply = response.json()
            choice = reply["choices"][0]
            message = choice["message"]
            if not isinstance(message, Mapping):
                raise TypeError("message is not an object")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise self.server_error(f"{self.base_url}: the reply holds no message ({exc})") from exc
        usage = reply.get("usage")
        input_tokens = _count(usage, "prompt_tokens")
        problem = self._shrunk(input_tokens, wire_messages)
        if choice.get("finish_reason") == "length":
            problem = (
                f"the model's reply was cut off at the {self.max_output_tokens}-token output limit"
            )
        return ModelTurn(
            text=message.get("content") or "",
            calls=_calls(message),
            input_tokens=input_tokens,
            output_tokens=_count(usage, "completion_tokens"),
            problem=problem,
        )

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> ModelTurn:
        """Send the conversation and return the model's next turn.

        Args:
            messages: Dicts with "role" and "content"; an assistant message may carry
                "tool_calls" (id, name, arguments), and a tool message its "tool_call_id".
            tools: Dicts with "name", "description" and a JSON Schema "parameters".

        Raises:
            ModelServerError: (or the subclass in `server_error`) On a transport error, a
                timeout, a 5xx, or a reply with no message object.
            ValueError: On a 4xx other than a context-window 400 (a wrong URL, model or key).
        """
        wire_messages = [_wire_message(message) for message in messages]
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "messages": wire_messages,
            "tools": _tool_specs(tools),
        }
        response = self._post(body)
        text = response.text[:_ERROR_BODY_CHARS]
        if response.status_code >= 500:
            raise self.server_error(f"{self.base_url}: HTTP {response.status_code}: {text}")
        if response.status_code == 400 and _CONTEXT_ERROR.search(text):
            reason = f"the conversation no longer fits the server's context window ({text})"
            return ModelTurn(problem=reason)
        if response.status_code >= 400:
            raise ValueError(f"{self.base_url}: HTTP {response.status_code}: {text}")
        return self._turn(response, wire_messages)

    # An agent with no wrapper can hand the client to a loop that calls `respond`.
    respond = chat
