"""The auditor's AuditorModel for an OpenAI-compatible chat server (decision 0009).

The agents' model is self-hosted, Gemma 4 E4B or Phi-4-mini, on vLLM or on Ollama. Both
serve POST <base_url>/chat/completions with tool calls, so one adapter covers both.

It does three things and judges nothing:
- Turns the auditor's messages and tools into the server's format, and asks at temperature 0.
- Turns the reply into an AuditorTurn: the text, the tool calls as the model sent them, and
  the token counts the server reported. A count the server leaves out is None, never 0, so
  the auditor loop stops the audit and records why (decision 0009, pilot check 1). Arguments
  that are not valid JSON are passed on as the raw string, and the auditor's tools answer
  the model with an error it can correct.
- Names itself "<model>@<revision>, <quantization>", which goes into every report's
  `auditor_model`. A report must say exactly what ran (hard rule 8; decision 0009, pilot
  check 4), so the revision and quantization are required.

A transport error, a timeout, a 5xx, or a reply with no message raises AuditorServerError,
which stops the audit (AuditorModel's contract); write_report then saves no report. A 4xx
is a configuration mistake (a wrong URL, model or key) and raises ValueError.

From the environment (or .env):
    TUNECHECK_AUDITOR_BASE_URL       the API root, for example http://agents-vm:8000/v1
    TUNECHECK_AUDITOR_MODEL          the served model id
    TUNECHECK_AUDITOR_REVISION       the pinned Hub commit (or the Ollama model digest)
    TUNECHECK_AUDITOR_QUANTIZATION   for example bf16, or an Ollama tag such as q4_K_M
    TUNECHECK_AUDITOR_API_KEY        optional; sent as a bearer token if set
"""

import json
import logging
import os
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
_REQUIRED_ENV = (ENV_BASE_URL, ENV_MODEL, ENV_REVISION, ENV_QUANTIZATION)

DEFAULT_TIMEOUT_S = 120.0
# The most tokens one reply may write. Each turn's input is limited by the audit's
# max_tokens budget; this bounds the output of a single turn.
DEFAULT_MAX_OUTPUT_TOKENS = 2048


class AuditorServerError(RuntimeError):
    """The agents' model server failed or sent no usable reply. It stops the audit."""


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
                    "arguments": json.dumps(call["arguments"])
                    if isinstance(call["arguments"], Mapping)
                    else str(call["arguments"]),
                },
            }
            for call in calls
        ]
    return wire


def _arguments(
    raw: Any,
) -> Any:
    """A call's arguments as an object, or as the model sent them if they are not JSON."""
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


def _required(
    **values: Any,
) -> None:
    """Refuse an empty or non-string setting, naming it."""
    bad = sorted(
        name for name, value in values.items() if not isinstance(value, str) or not value.strip()
    )
    if bad:
        raise ValueError(f"the auditor's model needs non-empty {bad}")


class OpenAICompatibleAuditor:
    """An AuditorModel served by vLLM or Ollama through the OpenAI chat API.

    Args:
        base_url: The API root, for example http://agents-vm:8000/v1.
        model: The served model id.
        revision: The pinned Hub commit, or the Ollama model digest.
        quantization: How the weights are served, for example "bf16" or "q4_K_M".
        api_key: Sent as a bearer token if given.
        timeout_s: Per-request timeout, in seconds.
        max_output_tokens: The most tokens one reply may write.
        client: An httpx client to use instead of a new one, for tests.

    Raises:
        ValueError: If a setting is empty, or a limit is not a positive number.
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
        _required(base_url=base_url, model=model, revision=revision, quantization=quantization)
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, int | float) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be a positive number, got {timeout_s!r}")
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise ValueError(
                f"max_output_tokens must be a whole number of at least 1, got {max_output_tokens!r}"
            )
        self.model = model
        self.name = f"{model}@{revision}, {quantization}"
        self.base_url = base_url.rstrip("/")
        self.max_output_tokens = max_output_tokens
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout_s)

    def respond(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> AuditorTurn:
        """Send the conversation and return the model's next turn.

        Raises:
            AuditorServerError: On a transport error, a timeout, a 5xx, or a reply with no
                message. It stops the audit.
            ValueError: On a 4xx (a wrong URL, model or key).
        """
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "messages": [_wire_message(message) for message in messages],
            "tools": _tool_specs(tools),
        }
        url = f"{self.base_url}/chat/completions"
        try:
            response = self._client.post(url, json=body, headers=self._headers)
        except httpx.TransportError as exc:
            raise AuditorServerError(f"{url}: {exc}") from exc
        if response.status_code >= 500:
            raise AuditorServerError(f"{url}: HTTP {response.status_code}")
        if response.status_code >= 400:
            raise ValueError(f"{url}: HTTP {response.status_code}: {response.text[:200]}")
        try:
            reply = response.json()
            message = reply["choices"][0]["message"]
            if not isinstance(message, Mapping):
                raise TypeError("message is not an object")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise AuditorServerError(f"{url}: the reply holds no message ({exc})") from exc
        usage = reply.get("usage") if isinstance(reply, Mapping) else None
        return AuditorTurn(
            text=message.get("content") or "",
            calls=_calls(message),
            input_tokens=_count(usage, "prompt_tokens"),
            output_tokens=_count(usage, "completion_tokens"),
        )


def auditor_model_from_env() -> OpenAICompatibleAuditor:
    """Build the auditor's model from the environment, after loading .env.

    Raises:
        ValueError: If a required variable is not set, naming every missing one.
    """
    load_dotenv()
    missing = [name for name in _REQUIRED_ENV if not os.environ.get(name, "").strip()]
    if missing:
        raise ValueError(
            f"set {missing} in .env for the auditor's model (decision 0009); "
            f"{ENV_API_KEY} is optional"
        )
    return OpenAICompatibleAuditor(
        base_url=os.environ[ENV_BASE_URL],
        model=os.environ[ENV_MODEL],
        revision=os.environ[ENV_REVISION],
        quantization=os.environ[ENV_QUANTIZATION],
        api_key=os.environ.get(ENV_API_KEY) or None,
    )
