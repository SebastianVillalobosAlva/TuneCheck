"""The auditor's AuditorModel for an OpenAI-compatible chat server (decision 0009).

The agents' model is self-hosted, Gemma 4 E4B or Phi-4-mini, on vLLM or on Ollama. Both
serve POST <base_url>/chat/completions with tool calls, so one adapter covers both.

What it does with each turn:
- Sends the auditor's messages and tools in the server's format, at temperature 0.
- Returns the text, the tool calls, and the token counts the server reported. A count the
  server leaves out is None, never 0, so the auditor loop stops the audit and records why
  (decision 0009, pilot check 1).
- Tool-call arguments: empty arguments are read as {}. Arguments that are not a JSON object
  reach the auditor's tools as sent, and the tools answer the model with an error it can
  correct. In the history it sends back, such a call's arguments are replayed as "{}",
  because both servers parse replayed arguments and refuse anything that is not a JSON
  object, which would end the audit on the next turn.
- An answer that cannot be used as a turn becomes a turn with `problem` set, and the loop
  stops the audit with that reason, so the report is a recorded fallback, not a lost audit:
  a reply cut off at the output limit (`finish_reason` "length"); a 400 saying the
  conversation no longer fits the server's context window (vLLM); or a turn whose prompt
  is reported as no longer than the previous turn's, which means the server cut the
  conversation to fit its window (Ollama does that silently; pilot check 2). Each turn
  repeats the whole conversation and adds to it, so its prompt must grow.
- Names itself "<model>@<revision>, <quantization>", which goes into every report's
  `auditor_model`, so a report says exactly what was configured to run (hard rule 8;
  pilot check 4). The adapter does not ask the server to confirm it.

A transport error, a timeout, a 5xx, or a reply with no message object raises
AuditorServerError, which stops the audit (AuditorModel's contract); write_report then
saves no report. Any other 4xx is a configuration mistake (a wrong URL, model or key) and
raises ValueError. A reply with no text and no tool calls is a turn like any other: the
loop asks the model to call a tool.

From the environment (or .env):
    TUNECHECK_AUDITOR_BASE_URL           the API root, for example http://agents-vm:8000/v1
    TUNECHECK_AUDITOR_MODEL              the served model id
    TUNECHECK_AUDITOR_REVISION           the pinned Hub commit (or the Ollama model digest)
    TUNECHECK_AUDITOR_QUANTIZATION       for example bf16, or an Ollama tag such as q4_K_M
    TUNECHECK_AUDITOR_API_KEY            optional; sent as a bearer token if set
    TUNECHECK_AUDITOR_TIMEOUT_S          optional; seconds per request (default 120)
    TUNECHECK_AUDITOR_MAX_OUTPUT_TOKENS  optional; the most tokens one reply may write
                                         (default 4096)
On Ollama, raise its context window (OLLAMA_CONTEXT_LENGTH) above the audit's max_tokens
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

from tunecheck.audit.auditor import AuditorCall, AuditorTurn

logger = logging.getLogger(__name__)

ENV_BASE_URL = "TUNECHECK_AUDITOR_BASE_URL"
ENV_MODEL = "TUNECHECK_AUDITOR_MODEL"
ENV_REVISION = "TUNECHECK_AUDITOR_REVISION"
ENV_QUANTIZATION = "TUNECHECK_AUDITOR_QUANTIZATION"
ENV_API_KEY = "TUNECHECK_AUDITOR_API_KEY"
ENV_TIMEOUT_S = "TUNECHECK_AUDITOR_TIMEOUT_S"
ENV_MAX_OUTPUT_TOKENS = "TUNECHECK_AUDITOR_MAX_OUTPUT_TOKENS"
_REQUIRED_ENV = (ENV_BASE_URL, ENV_MODEL, ENV_REVISION, ENV_QUANTIZATION)

DEFAULT_TIMEOUT_S = 120.0
# The most tokens one reply may write. A long submit_findings call (an overview and
# about ten findings) passes 2,048, so the default leaves room; set it from .env.
DEFAULT_MAX_OUTPUT_TOKENS = 4096
# Words vLLM and other OpenAI-compatible servers use in a 400 for a conversation that no
# longer fits the context window.
_CONTEXT_ERROR = re.compile(r"context length|context window|max_model_len|maximum context", re.I)
_ERROR_BODY_CHARS = 500


class AuditorServerError(RuntimeError):
    """The agents' model server failed or sent no usable reply. It stops the audit."""


def _new_client(
    timeout_s: float,
) -> httpx.Client:
    """The HTTP client for one adapter. A function, so tests can replace it."""
    return httpx.Client(timeout=timeout_s)


def _tool_specs(
    tools: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The auditor's tools in the server's function-calling format."""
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
    """One auditor message in the server's format."""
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
) -> tuple[AuditorCall, ...]:
    """The reply's tool calls, as the model sent them. The auditor loop checks them."""
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") if isinstance(call, Mapping) else None
        function = function if isinstance(function, Mapping) else {}
        calls.append(
            AuditorCall(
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
        raise ValueError(f"the auditor's model needs non-empty {bad}")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
    number = isinstance(timeout_s, int | float) and not isinstance(timeout_s, bool)
    if not number or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"timeout_s must be a finite number above 0, got {timeout_s!r}")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError(
            f"max_output_tokens must be a whole number of at least 1, got {max_output_tokens!r}"
        )


class OpenAICompatibleAuditor:
    """An AuditorModel served by vLLM or Ollama through the OpenAI chat API.

    One adapter serves one audit (llm_auditor asks for a fresh one each time), so it can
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
        self._last_prompt_tokens: int | None = None

    def _post(
        self,
        body: dict[str, Any],
    ) -> httpx.Response:
        """Send one request, or raise AuditorServerError on a transport error or timeout."""
        url = f"{self.base_url}/chat/completions"
        try:
            return self._client.post(url, json=body, headers=self._headers, timeout=self.timeout_s)
        except httpx.TransportError as exc:
            raise AuditorServerError(f"{url}: {exc!r}") from exc

    def _shrunk(
        self,
        prompt_tokens: Any,
    ) -> str | None:
        """Why this turn's prompt size shows a cut conversation, or None."""
        previous, self._last_prompt_tokens = self._last_prompt_tokens, None
        if type(prompt_tokens) is not int:
            return None
        self._last_prompt_tokens = prompt_tokens
        if previous is not None and prompt_tokens <= previous:
            return (
                f"the server reported {prompt_tokens} prompt tokens, no more than the previous "
                f"turn's {previous}, so it likely cut the conversation to fit its context window"
            )
        return None

    def _turn(
        self,
        response: httpx.Response,
    ) -> AuditorTurn:
        """The turn a 2xx reply holds, with `problem` set if it cannot be used."""
        try:
            reply = response.json()
            choice = reply["choices"][0]
            message = choice["message"]
            if not isinstance(message, Mapping):
                raise TypeError("message is not an object")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise AuditorServerError(
                f"{self.base_url}: the reply holds no message ({exc})"
            ) from exc
        usage = reply.get("usage")
        input_tokens = _count(usage, "prompt_tokens")
        problem = self._shrunk(input_tokens)
        if choice.get("finish_reason") == "length":
            problem = (
                f"the model's reply was cut off at the {self.max_output_tokens}-token output limit"
            )
        return AuditorTurn(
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
    ) -> AuditorTurn:
        """Send the conversation and return the model's next turn.

        Raises:
            AuditorServerError: On a transport error, a timeout, a 5xx, or a reply with no
                message object. It stops the audit.
            ValueError: On a 4xx other than a context-window 400 (a wrong URL, model or key).
        """
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "messages": [_wire_message(message) for message in messages],
            "tools": _tool_specs(tools),
        }
        response = self._post(body)
        text = response.text[:_ERROR_BODY_CHARS]
        if response.status_code >= 500:
            raise AuditorServerError(f"{self.base_url}: HTTP {response.status_code}: {text}")
        if response.status_code == 400 and _CONTEXT_ERROR.search(text):
            reason = f"the conversation no longer fits the server's context window ({text})"
            return AuditorTurn(problem=reason)
        if response.status_code >= 400:
            raise ValueError(f"{self.base_url}: HTTP {response.status_code}: {text}")
        return self._turn(response)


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


def auditor_model_from_env() -> OpenAICompatibleAuditor:
    """Build the auditor's model from the environment, after loading .env.

    Raises:
        ValueError: If a required variable is not set (naming every missing one), or a
            setting is malformed.
    """
    load_dotenv()
    missing = [name for name in _REQUIRED_ENV if not os.environ.get(name, "").strip()]
    if missing:
        raise ValueError(
            f"set {missing} in .env for the auditor's model (decision 0009); "
            f"{ENV_API_KEY}, {ENV_TIMEOUT_S} and {ENV_MAX_OUTPUT_TOKENS} are optional"
        )
    return OpenAICompatibleAuditor(
        base_url=os.environ[ENV_BASE_URL],
        model=os.environ[ENV_MODEL],
        revision=os.environ[ENV_REVISION],
        quantization=os.environ[ENV_QUANTIZATION],
        api_key=os.environ.get(ENV_API_KEY) or None,
        timeout_s=_env_number(ENV_TIMEOUT_S, float, DEFAULT_TIMEOUT_S),
        max_output_tokens=_env_number(ENV_MAX_OUTPUT_TOKENS, int, DEFAULT_MAX_OUTPUT_TOKENS),
    )
