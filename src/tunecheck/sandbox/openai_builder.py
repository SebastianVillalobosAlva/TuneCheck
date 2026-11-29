"""The eval builder's BuilderModel for an OpenAI-compatible chat server (decision 0009).

A thin wrapper over the shared client in `tunecheck.agent_model`, which holds the request
format, the `problem` rules (a cut-off reply, a context-window 400, a prompt that stops
growing), the settings checks and the error handling that the module docstring there
describes. This file only maps its `ModelTurn` to `BuilderTurn`, names `BuilderServerError`,
and reads the `TUNECHECK_BUILDER_*` variables (falling back to the shared
`TUNECHECK_AGENT_*` ones).

Two behaviours the drafting loop depends on, both from the shared client: a token count the
server leaves out is None, never 0, so the loop stops the run and records why; and a turn
whose `problem` is set stops the run with that reason (`DraftRun.stop_reason`), keeping the
cases accepted so far. A transport error, a timeout, a 5xx, or a reply with no message
object raises BuilderServerError; the drafting loop catches any model failure and stops the
run with "the model raised ...". Any other 4xx raises ValueError.

The model names itself "<model>@<revision>, <quantization>", which goes into
`DraftRun.drafted_by` (hard rule 8).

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
Each falls back to the same name with TUNECHECK_AGENT_ in place of TUNECHECK_BUILDER_.
On Ollama, raise its context window (OLLAMA_CONTEXT_LENGTH) above the run's max_tokens
budget; its OpenAI endpoint cannot set it per request.
"""

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from dotenv import load_dotenv

from tunecheck.agent_model import (
    ModelServerError,
    ModelTurn,
    OpenAIChatClient,
    env_name,
    settings_from_env,
)
from tunecheck.sandbox.eval_builder import BuilderCall, BuilderTurn

logger = logging.getLogger(__name__)

_AGENT = "BUILDER"
ENV_BASE_URL = env_name(_AGENT, "BASE_URL")
ENV_MODEL = env_name(_AGENT, "MODEL")
ENV_REVISION = env_name(_AGENT, "REVISION")
ENV_QUANTIZATION = env_name(_AGENT, "QUANTIZATION")
ENV_API_KEY = env_name(_AGENT, "API_KEY")
ENV_TIMEOUT_S = env_name(_AGENT, "TIMEOUT_S")
ENV_MAX_OUTPUT_TOKENS = env_name(_AGENT, "MAX_OUTPUT_TOKENS")

DEFAULT_TIMEOUT_S = 120.0
# The most tokens one reply may write. A propose_case call is a few hundred tokens.
DEFAULT_MAX_OUTPUT_TOKENS = 2048


class BuilderServerError(ModelServerError):
    """The agents' model server failed or sent no usable reply. It stops the draft run."""


def _new_client(
    timeout_s: float,
) -> httpx.Client:
    """The HTTP client for one adapter. A function, so tests can replace it."""
    return httpx.Client(timeout=timeout_s)


def _builder_turn(
    turn: ModelTurn,
) -> BuilderTurn:
    """The shared client's turn as the drafting loop's turn."""
    return BuilderTurn(
        text=turn.text,
        calls=tuple(BuilderCall(c.call_id, c.name, c.arguments) for c in turn.calls),
        input_tokens=turn.input_tokens,
        output_tokens=turn.output_tokens,
        problem=turn.problem,
    )


class OpenAICompatibleBuilder(OpenAIChatClient):
    """A BuilderModel served by vLLM or Ollama through the OpenAI chat API.

    One adapter serves one draft run (make a fresh one for each), so it can compare each
    turn's prompt size with the turn before. Arguments are those of
    `tunecheck.agent_model.OpenAIChatClient`.

    Raises:
        ValueError: If a setting is empty or malformed, or a limit is out of range.
    """

    server_error = BuilderServerError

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
        super().__init__(
            base_url=base_url,
            model=model,
            revision=revision,
            quantization=quantization,
            api_key=api_key,
            timeout_s=timeout_s,
            max_output_tokens=max_output_tokens,
            client=client,
            client_factory=lambda timeout: _new_client(timeout),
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
        return _builder_turn(self.chat(messages, tools))


def builder_model_from_env() -> OpenAICompatibleBuilder:
    """Build the eval builder's model from the environment, after loading .env.

    Raises:
        ValueError: If a required variable is not set (naming every missing one), or a
            setting is malformed.
    """
    load_dotenv()
    settings = settings_from_env(_AGENT, default_max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS)
    return OpenAICompatibleBuilder(**settings)
