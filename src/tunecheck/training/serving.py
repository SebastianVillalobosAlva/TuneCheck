"""Connect the sandbox's ChatModel interface to a vLLM or Ollama chat server.

Create one model instance per episode. The adapter keeps the tool-call IDs that
the OpenAI chat API requires when replaying tool results on later turns.

vLLM is the runtime for every reported number. Ollama is only for trying
TuneCheck on a laptop: it ignores ``chat_template_kwargs``, so the adapter sends
``reasoning_effort`` instead.

With thinking mode off, a turn that still thinks is refused. On Ollama, reasoning
in its own field or a <think> tag in the content means the server ignored the
pin, so the turn raises ModelServerError: the run stops and is not scored as the
model's behaviour. On vLLM the chat template applies the pin in the prompt, so a
<think> tag in the content is the model's own text: the turn raises ValueError
and the episode is kept as an error. vLLM's separate reasoning field is not
refused; it is scanned for call attempts, as before.
"""

import ipaddress
import json
import math
import re
import time
from copy import deepcopy
from typing import Any

import httpx

from tunecheck.contracts import Message, ToolSpec
from tunecheck.sandbox import ModelServerError, ModelTurn, ToolCall, to_openai_tools

SERVERS = ("vllm", "ollama")
_THINK_TAG = re.compile(r"<\s*/?\s*think\b[^>]*>", re.IGNORECASE)


def _thinking_fields(
    server: str,
    thinking_mode: bool,
) -> dict[str, Any]:
    """Return the request fields that pin Qwen3 thinking mode on this server."""
    if server == "ollama":
        # Qwen3 on Ollama has only on and off; every level other than "none" turns it on.
        return {"reasoning_effort": "high" if thinking_mode else "none"}
    return {"chat_template_kwargs": {"enable_thinking": thinking_mode}}


def _validate_base_url(base_url: str) -> httpx.URL:
    """Reject endpoint configuration errors before the first request is sent."""
    try:
        url = httpx.URL(base_url)
    except httpx.InvalidURL as exc:
        raise ValueError("base_url must be a valid absolute HTTP(S) URL") from exc
    if url.scheme not in {"http", "https"} or not url.host:
        raise ValueError("base_url must be an absolute HTTP(S) URL")
    if not re.fullmatch(rb"[A-Za-z0-9_.:-]+", url.raw_host):
        raise ValueError("base_url has an invalid hostname")
    if ":" in url.host:
        try:
            ipaddress.IPv6Address(url.host)
        except ValueError as exc:
            raise ValueError("base_url has an invalid IPv6 host") from exc
    else:
        hostname = url.raw_host.decode("ascii").removesuffix(".")
        label = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
        if len(hostname) > 253 or any(
            not re.fullmatch(label, part) for part in hostname.split(".")
        ):
            raise ValueError("base_url has an invalid hostname")
    if url.port is not None and not 1 <= url.port <= 65535:
        raise ValueError("base_url port must be between 1 and 65535")
    if url.query or url.fragment or "?" in base_url or "#" in base_url:
        raise ValueError("base_url must not contain a query or fragment")
    if not url.path.rstrip("/").endswith("/v1"):
        raise ValueError("base_url must end in /v1")
    return url


def _finite_json(text: str) -> Any:
    value = json.loads(text)
    json.dumps(value, allow_nan=False)
    return value


def _json_tool_attempts(value: Any) -> list[str]:
    if isinstance(value, list):
        return [attempt for item in value for attempt in _json_tool_attempts(item)]
    if not isinstance(value, dict):
        return []
    if "name" in value and ("arguments" in value or "parameters" in value):
        return [json.dumps(value)]
    return [attempt for nested in value.values() for attempt in _json_tool_attempts(nested)]


def _object_end(text: str, start: int) -> int:
    """Find a malformed object's boundary without consuming an adjacent call."""
    depth = 0
    quoted = escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return len(text)


def _unparsed_tool_attempts(text: str) -> list[str]:
    """Find raw call payloads; a bare marker mentioned in prose is not a call."""
    # Complete envelopes count even when preceded by prose or containing non-JSON.
    marker = r"<(tool_calls?|function_call|function)(?=[\s>/=]|$)[^>]*>"
    spans = []
    attempts = []
    for match in re.finditer(marker, text, re.IGNORECASE):
        if spans and match.start() < spans[-1][1]:
            continue
        closing = re.search(r"</" + match[1] + r"\s*>", text[match.end() :], re.IGNORECASE)
        if match[0].endswith("/>"):
            end = match.end()
        elif closing:
            end = match.end() + closing.end()
        elif (
            not text[match.end() :].strip()
            or text[match.end() :].lstrip().startswith(("{", "["))
            or (
                not text[: match.start()].strip()
                and not text[match.end() : match.end() + 1].isspace()
            )
        ):
            end = len(text)
        else:
            continue
        spans.append((match.start(), end))
        attempts.append(text[match.start() : end])
    if not spans and re.fullmatch(r"<(?:tool_calls?|function_call)", text.strip(), re.IGNORECASE):
        return [text]
    if not spans:
        marker = re.search(
            r"\[TOOL_CALLS\]|</(?:tool_calls?|function_call)\s*>", text, re.IGNORECASE
        )
        if marker and (not text[: marker.start()].strip() or text.lstrip().startswith(("{", "["))):
            return [text]
    # Decode JSON at any position; consume successful values once so nested calls
    # aren't counted twice. Fences require no special regex or backtracking.
    decoder = json.JSONDecoder()
    cursor = 0
    while cursor < len(text):
        covered = next((end for start, end in spans if start <= cursor < end), None)
        if covered is not None:
            cursor = covered
            continue
        if text[cursor] not in "{[":
            cursor += 1
            continue
        try:
            value, end = decoder.raw_decode(text, cursor)
        except ValueError:
            # A recognizable call header remains an attempt when its argument
            # value is truncated or malformed; do not execute or repair it.
            header = re.match(
                r'\{\s*"name"\s*:\s*"(?:[^"\\]|\\.)*"\s*,\s*"(?:arguments|parameters)"\s*:',
                text[cursor:],
            )
            if header:
                end = _object_end(text, cursor)
                attempts.append(text[cursor:end])
                cursor = end
                continue
            cursor += 1
            continue
        attempts.extend(_json_tool_attempts(value))
        cursor = end
    return attempts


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
        server: "vllm" (default) or "ollama". Ollama is for laptop trials only.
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
        server: str = "vllm",
    ) -> None:
        parsed_url = _validate_base_url(base_url)
        if not model:
            raise ValueError("model must not be empty")
        if server not in SERVERS:
            raise ValueError(f"server must be one of {SERVERS}, got {server!r}")
        if type(thinking_mode) is not bool:
            raise ValueError("thinking_mode must be True or False")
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
        if timeout_s > max_elapsed_s:
            raise ValueError("timeout_s must not exceed max_elapsed_s")
        self._requests: list[dict[str, Any]] = []
        self._max_output_tokens = max_output_tokens
        self._max_elapsed_s = max_elapsed_s
        self._timeout_s = timeout_s
        self._started: float | None = None
        self._charged_tokens = 0
        self._raw_turns: list[Any] = []
        self._endpoint = f"{str(parsed_url).rstrip('/')}/chat/completions"
        self._model = model
        self._server = server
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
        """Return configured settings; sent_requests records the actual HTTP requests."""
        return {
            "thinking_mode": self._thinking_mode,
            "temperature": 0,
            "max_tokens": self._max_tokens,
            "max_output_tokens": self._max_output_tokens,
            "max_elapsed_s": self._max_elapsed_s,
            "timeout_s": self._timeout_s,
        }

    @property
    def server(self) -> str:
        """Return the server kind, "vllm" or "ollama", so a run can record its runtime."""
        return self._server

    @property
    def sent_requests(self) -> list[dict[str, Any]]:
        """Return serialized requests and transport timeouts, including failed calls."""
        return deepcopy(self._requests)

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

    def _check_thinking_pin(
        self,
        answer: dict[str, Any],
    ) -> None:
        """Refuse a thinking-off turn that thought anyway (see the module docstring)."""
        if self._thinking_mode:
            return
        content = answer.get("content")
        inline = isinstance(content, str) and _THINK_TAG.search(content) is not None
        if self._server == "ollama":
            if any(answer.get(key) for key in ("reasoning", "reasoning_content")):
                raise ModelServerError(
                    "Ollama ignored the thinking pin: returned reasoning while thinking mode is off"
                )
            if inline:
                raise ModelServerError(
                    "Ollama ignored the thinking pin: returned a <think> tag while thinking "
                    "mode is off"
                )
        elif inline:
            raise ValueError("model text has a <think> tag while thinking mode is off")

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        """Return a turn, retaining invalid attempts for the Sandbox to score.

        Server outages, and a 404 for a model id the server stopped serving,
        raise ModelServerError so the caller can resume the run.
        Invalid or incomplete responses raise ordinary errors immediately. Their
        raw payloads remain available without executing partial tool calls or
        adding actions that the model never attempted.
        """
        if self._started is None:
            self._started = time.monotonic()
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
            **_thinking_fields(self._server, self._thinking_mode),
        }
        request = self._client.build_request(
            "POST", self._endpoint, json=body, timeout=min(self._timeout_s, remaining_s)
        )

        def record_sent(sent: httpx.Request) -> None:
            # The final request hook sees auth replacements and prior hook edits.
            sent.read()
            try:
                sent_body = json.loads(sent.content)
            except ValueError:
                sent_body = {"unparsed_request": sent.content.decode(errors="replace")}
            self._requests.append(
                {
                    "body": sent_body,
                    "timeout": deepcopy(sent.extensions.get("timeout", {})),
                    "elapsed_s": self._max_elapsed_s - remaining_s,
                    "response_index": len(self._raw_turns),
                }
            )

        self._client.event_hooks["request"].append(record_sent)
        try:
            response = self._client.send(request)
        except httpx.RequestError as exc:
            self.usage_complete = False
            if (
                isinstance(exc, httpx.ReadTimeout)
                and time.monotonic() - self._started >= self._max_elapsed_s
            ):
                raise ValueError("episode budget exceeded: elapsed time") from exc
            raise ModelServerError(f"vLLM transport failed: {exc}") from exc
        finally:
            self._client.event_hooks["request"].remove(record_sent)
        if response.is_error:
            self.usage_complete = False
            detail = f"vLLM HTTP {response.status_code}: {response.text[:500]}"
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                # 404: the server no longer serves this model id. The model did nothing wrong.
                if response.status_code >= 500 or response.status_code == 404:
                    raise ModelServerError(detail) from exc
                raise ValueError(detail) from exc
        try:
            data = _finite_json(response.text)
            raw = deepcopy(data)
        except (ValueError, RecursionError) as exc:
            self.usage_complete = False
            self._raw_turns.append({"unparsed_response": response.text})
            raise ValueError("vLLM response is not valid finite JSON") from exc
        self._raw_turns.append(raw)
        self._record_usage(data, requested_tokens)
        try:
            choice = data["choices"][0]
            answer = choice["message"]
            if not isinstance(answer, dict):
                raise TypeError("message is not an object")
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("vLLM response has no chat message") from exc
        # Checked before the token limit: on Ollama, ignored thinking is why turns run out.
        self._check_thinking_pin(answer)
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length":
            raise ValueError("vLLM response stopped at the token limit")
        if finish_reason not in ("stop", "tool_calls"):
            raise ValueError(f"vLLM response has unsupported finish_reason: {finish_reason!r}")
        if time.monotonic() - self._started >= self._max_elapsed_s:
            raise ValueError("episode budget exceeded: elapsed time")
        if self._charged_tokens > self._max_output_tokens:
            raise ValueError("episode budget exceeded: output tokens")
        content = answer.get("content")
        reasoning = answer.get("reasoning")
        if not reasoning:
            reasoning = answer.get("reasoning_content")
        if content is not None and not isinstance(content, str):
            raise ValueError("vLLM response content must be a string or null")
        if any(
            answer.get(key) is not None and not isinstance(answer[key], str)
            for key in ("reasoning", "reasoning_content")
        ):
            raise ValueError("vLLM response reasoning must be a string or null")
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
        if answer.get("function_call") is not None:
            calls.append(
                self._record_call(
                    {"legacy_function_call": answer["function_call"]}, next_step + len(calls)
                )
            )
        scan_texts = [content or ""]
        if not calls:
            scan_texts.extend(
                dict.fromkeys(answer.get(key) or "" for key in ("reasoning", "reasoning_content"))
            )
        for field_text in scan_texts:
            for text in _unparsed_tool_attempts(field_text):
                calls.append(
                    self._record_call({"unparsed_tool_content": text}, next_step + len(calls))
                )
        if finish_reason == "tool_calls" and not calls:
            calls.append(self._record_call({"unparsed_tool_calls": raw_calls}, next_step))
        return ModelTurn(content=content or "", tool_calls=calls, reasoning=reasoning)
