"""The eval builder's BuilderModel for an OpenAI-compatible chat server (decision 0009).

The agents' model is self-hosted, Gemma 4 E4B or Phi-4-mini, on vLLM or on Ollama. Both
serve POST <base_url>/chat/completions with tool calls, so one adapter covers both.

This is a Sandbox copy of Audit's `tunecheck.audit.openai_auditor`, adapted to
`BuilderModel` and `BuilderTurn`. Sandbox may not import from Audit (root rule 3), so it
lives here. The two differ only in the turn types, the error class and the env names.
Decision 0009 calls for one model client every agent shares; when Sharanya (Audit) and
the team agree on that, this file and `openai_auditor.py` collapse into it, and each
section keeps only a thin wrapper that picks its own env prefix. Keep the two files
in step until then.

What it does with each turn:
- Sends the builder's messages and tools in the server's format, at temperature 0.
- Returns the text, the tool calls, and the token counts the server reported. A count the
  server leaves out is None, never 0, so the drafting loop stops the run and records why.
- Tool-call arguments: empty arguments are read as {}. Arguments that are not a JSON object
  reach the loop as sent, and the loop answers the model with an error it can correct. In
  the history it sends back, such a call's arguments are replayed as "{}", because both
  servers refuse replayed arguments that are not a JSON object.
- An answer that cannot be used as a turn becomes a turn with `problem` set, and the loop
  stops the run with that reason (`DraftRun.stop_reason`), keeping the cases accepted so
  far: a reply cut off at the output limit (`finish_reason` "length"); a 400 saying the
  conversation no longer fits the server's context window (vLLM); or a turn whose prompt
  is reported as no longer than the previous turn's, which means the server cut the
  conversation to fit its window (Ollama does that silently). Each turn repeats the whole
  conversation and adds to it, so its prompt must grow.
- Names itself "<model>@<revision>, <quantization>", which goes into `DraftRun.drafted_by`,
  so a draft says exactly what was configured to run (hard rule 8). The adapter does not
  ask the server to confirm it.

A transport error, a timeout, a 5xx, or a reply with no message object raises
BuilderServerError. The drafting loop catches any model failure and stops the run with
"the model raised ...". Any other 4xx is a configuration mistake (a wrong URL, model or
key) and raises ValueError. A reply with no text and no tool calls is a turn like any
other: the loop asks the model to call a tool.

The step and token caps are not set here: the caller passes `max_steps` and `max_tokens`
to `draft_suite`. `max_output_tokens` below only limits one reply.

From the environment (or .env):
    TUNECHECK_BUILDER_BASE_URL           the API root, for example http://127.0.0.1:8000/v1
    TUNECHECK_BUILDER_MODEL              the served model id
    TUNECHECK_BUILDER_REVISION           the pinned Hub commit (or the Ollama model digest)
    TUNECHECK_BUILDER_QUANTIZATION       for example bf16, or an Ollama tag such as q4_K_M
    TUNECHECK_BUILDER_API_KEY            optional; sent as a bearer token if set
    TUNECHECK_BUILDER_TIMEOUT_S          optional; seconds per request (default 120)
    TUNECHECK_BUILDER_MAX_OUTPUT_TOKENS  optional; the most tokens one reply may write
                                         (default 2048)
On Ollama, raise its context window (OLLAMA_CONTEXT_LENGTH) above the run's max_tokens
budget; its OpenAI endpoint cannot set it per request.
"""

import json
import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from dotenv import load_dotenv

from tunecheck.sandbox.eval_builder import BuilderCall, BuilderTurn

logger = logging.getLogger(__name__)

ENV_BASE_URL = "TUNECHECK_BUILDER_BASE_URL"
ENV_MODEL = "TUNECHECK_BUILDER_MODEL"
ENV_REVISION = "TUNECHECK_BUILDER_REVISION"
ENV_QUANTIZATION = "TUNECHECK_BUILDER_QUANTIZATION"
ENV_API_KEY = "TUNECHECK_BUILDER_API_KEY"
ENV_TIMEOUT_S = "TUNECHECK_BUILDER_TIMEOUT_S"
ENV_MAX_OUTPUT_TOKENS = "TUNECHECK_BUILDER_MAX_OUTPUT_TOKENS"
_REQUIRED_ENV = (ENV_BASE_URL, ENV_MODEL, ENV_REVISION, ENV_QUANTIZATION)

DEFAULT_TIMEOUT_S = 120.0
# How many earlier prompts are kept to find the one a new prompt continues.
_MAX_RECENT_PROMPTS = 32
# The most tokens one reply may write. A propose_case call is a few hundred tokens.
DEFAULT_MAX_OUTPUT_TOKENS = 2048
# Words vLLM and other OpenAI-compatible servers use in a 400 for a conversation that no
# longer fits the context window.
_CONTEXT_ERROR = re.compile(r"context length|context window|max_model_len|maximum context", re.I)
_ERROR_BODY_CHARS = 500


class BuilderServerError(RuntimeError):
    """The agents' model server failed or sent no usable reply. It stops the draft run."""


def _new_client(
    timeout_s: float,
) -> httpx.Client:
    """The HTTP client for one adapter. A function, so tests can replace it."""
    return httpx.Client(timeout=timeout_s)


def _tool_specs(
    tools: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The builder's tools in the server's function-calling format."""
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
    """A call's arguments as the history sends them back: always a JSON object.

    Both servers parse replayed arguments and refuse anything else. Arguments the model
    sent that were not an object were already answered with an error by the tools.
    """
    return json.dumps(dict(arguments)) if isinstance(arguments, Mapping) else "{}"


def _wire_message(
    message: Mapping[str, Any],
) -> dict[str, Any]:
    """One builder message in the server's format."""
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
) -> tuple[BuilderCall, ...]:
    """The reply's tool calls, as the model sent them. The drafting loop checks them."""
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") if isinstance(call, Mapping) else None
        function = function if isinstance(function, Mapping) else {}
        calls.append(
            BuilderCall(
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


def _check_settings(
    base_url: Any,
    model: Any,
    revision: Any,
    quantization: Any,
    timeout_s: Any,
    max_output_tokens: Any,
) -> None:
    """Refuse a setting the adapter cannot run with, naming it."""
    values = {"base_url": base_url, "model": model, "revision": revision}
    values["quantization"] = quantization
    bad = sorted(k for k, v in values.items() if not isinstance(v, str) or not v.strip())
    if bad:
        raise ValueError(f"the builder's model needs non-empty {bad}")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
    number = isinstance(timeout_s, int | float) and not isinstance(timeout_s, bool)
    if not number or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"timeout_s must be a finite number above 0, got {timeout_s!r}")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError(
            f"max_output_tokens must be a whole number of at least 1, got {max_output_tokens!r}"
        )


class OpenAICompatibleBuilder:
    """An BuilderModel served by vLLM or Ollama through the OpenAI chat API.

    One adapter serves one draft run (make a fresh one for each), so it can
    compare each turn's prompt size with the turn before.

    Args:
        base_url: The API root, starting with http:// or https://.
        model: The served model id.
        revision: The pinned Hub commit, or the Ollama model digest.
        quantization: How the weights are served, for example "bf16" or "q4_K_M".
        api_key: Sent as a bearer token if given.
        timeout_s: Per-request timeout, in seconds; applied to every request.
        max_output_tokens: The most tokens one reply may write.
        client: An httpx client to use instead of a new one, for tests.

    Raises:
        ValueError: If a setting is empty or malformed, or a limit is out of range.
    """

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
    ) -> None:
        _check_settings(base_url, model, revision, quantization, timeout_s, max_output_tokens)
        self.model = model
        self.name = f"{model}@{revision}, {quantization}"
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.max_output_tokens = max_output_tokens
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or _new_client(self.timeout_s)
        self._recent_prompts: list[tuple[list[dict[str, Any]], int | None]] = []

    def _post(
        self,
        body: dict[str, Any],
    ) -> httpx.Response:
        """Send one request, or raise BuilderServerError on a transport error or timeout."""
        url = f"{self.base_url}/chat/completions"
        try:
            return self._client.post(url, json=body, headers=self._headers, timeout=self.timeout_s)
        except httpx.TransportError as exc:
            raise BuilderServerError(f"{url}: {exc!r}") from exc

    def _shrunk(
        self,
        prompt_tokens: Any,
        wire_messages: list[dict[str, Any]],
    ) -> str | None:
        """Why this turn's prompt size shows a cut conversation, or None.

        A prompt is compared only with the latest earlier prompt it continues, so
        a builder reused for a second draft run (a new conversation) is not
        compared with the first run's last turn.
        """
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
    ) -> BuilderTurn:
        """The turn a 2xx reply holds, with `problem` set if it cannot be used."""
        try:
            reply = response.json()
            choice = reply["choices"][0]
            message = choice["message"]
            if not isinstance(message, Mapping):
                raise TypeError("message is not an object")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise BuilderServerError(
                f"{self.base_url}: the reply holds no message ({exc})"
            ) from exc
        usage = reply.get("usage")
        input_tokens = _count(usage, "prompt_tokens")
        problem = self._shrunk(input_tokens, wire_messages)
        if choice.get("finish_reason") == "length":
            problem = (
                f"the model's reply was cut off at the {self.max_output_tokens}-token output limit"
            )
        return BuilderTurn(
            text=message.get("content") or "",
            calls=_calls(message),
            input_tokens=input_tokens,
            output_tokens=_count(usage, "completion_tokens"),
            problem=problem,
        )

    def respond(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> BuilderTurn:
        """Send the conversation and return the model's next turn.

        Raises:
            BuilderServerError: On a transport error, a timeout, a 5xx, or a reply with no
                message object. It stops the draft run.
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
            raise BuilderServerError(f"{self.base_url}: HTTP {response.status_code}: {text}")
        if response.status_code == 400 and _CONTEXT_ERROR.search(text):
            reason = f"the conversation no longer fits the server's context window ({text})"
            return BuilderTurn(problem=reason)
        if response.status_code >= 400:
            raise ValueError(f"{self.base_url}: HTTP {response.status_code}: {text}")
        return self._turn(response, wire_messages)


def _env_number(
    name: str,
    cast: type,
    default: float | int,
) -> Any:
    """An optional number from the environment, or the default if it is not set."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def builder_model_from_env() -> OpenAICompatibleBuilder:
    """Build the builder's model from the environment, after loading .env.

    Raises:
        ValueError: If a required variable is not set (naming every missing one), or a
            setting is malformed.
    """
    load_dotenv()
    missing = [name for name in _REQUIRED_ENV if not os.environ.get(name, "").strip()]
    if missing:
        raise ValueError(
            f"set {missing} in .env for the builder's model (decision 0009); "
            f"{ENV_API_KEY}, {ENV_TIMEOUT_S} and {ENV_MAX_OUTPUT_TOKENS} are optional"
        )
    return OpenAICompatibleBuilder(
        base_url=os.environ[ENV_BASE_URL],
        model=os.environ[ENV_MODEL],
        revision=os.environ[ENV_REVISION],
        quantization=os.environ[ENV_QUANTIZATION],
        api_key=os.environ.get(ENV_API_KEY) or None,
        timeout_s=_env_number(ENV_TIMEOUT_S, float, DEFAULT_TIMEOUT_S),
        max_output_tokens=_env_number(ENV_MAX_OUTPUT_TOKENS, int, DEFAULT_MAX_OUTPUT_TOKENS),
    )
