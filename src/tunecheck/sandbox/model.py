"""What the sandbox needs from a model, and a scripted fake for tests.

A real model (vLLM serving base or candidate, from Training) only has to
implement ChatModel.respond. It may also match SupportsTokenUsage, so its token
counts are recorded on the Episode, and SupportsClose, so run_suite closes it
after its episode. A model that matches neither, like ScriptedModel, runs as
before. Until a real model is served, ScriptedModel replays fixed turns so the
engine, the scorer, and the end-to-end run can be built and tested.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from tunecheck.contracts import Message, ToolSpec


@dataclass(frozen=True)
class ToolCall:
    """A tool call as the model emitted it."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelTurn:
    """One model response: text, any tool calls, and an optional thinking trace."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None


class ModelServerError(Exception):
    """The model server failed, not the model: refused connection, timeout, or a 5xx.

    A ChatModel raises this when the failure says nothing about the model's
    behavior. The runner records no episode for it; the run stops, and
    compare(resume=True) continues it once the server is back. run_suite
    records each one against its case, and stops retrying a case past
    max_server_errors_per_case (ServerErrorLimitReached). Any other exception
    from respond() is the model's own failure (a malformed tool call, a reply
    cut off at the token limit) and is kept as an error episode.
    """


class ChatModel(Protocol):
    """Anything that can take the conversation so far and return the next turn."""

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        """Return the model's next turn.

        Raises:
            ModelServerError: If the server failed rather than the model.
        """
        ...


# Optional extras a ChatModel may match. They are protocols rather than a base
# class so a model matches by having the members, without importing a Sandbox
# class: Training's VllmChatModel matches both as it is, and fakes match neither.
# isinstance checks only that the members exist; the runner checks their values.


@runtime_checkable
class SupportsTokenUsage(Protocol):
    """A model that counts the tokens it used in its episode.

    The members may be plain attributes or read-only properties. A fresh model
    starts at zero tokens with usage_complete True; run_episode refuses one that
    does not, since it has run before and its counts would add up two episodes.
    """

    @property
    def input_tokens(self) -> int:
        """Prompt tokens of every request sent in the episode so far."""
        ...

    @property
    def output_tokens(self) -> int:
        """Generated tokens of every request sent in the episode so far."""
        ...

    @property
    def usage_complete(self) -> bool:
        """False once the usage of any request already sent is unknown.

        That covers a response that left out its usage, but also a request whose
        reply could not be read or that timed out, since the server may still
        have generated tokens for it. The counts then cover only part of the
        episode and are not recorded.
        """
        ...


@runtime_checkable
class SupportsClose(Protocol):
    """A model that holds a resource, such as an HTTP client, to release after its episode."""

    def close(self) -> None:
        """Release the model's resources. The model is not used again."""
        ...


class ScriptedModel:
    """Replays a fixed list of turns, then answers with a final message.

    Args:
        turns: The turns to return, in order.
    """

    def __init__(self, turns: list[ModelTurn]) -> None:
        self._turns = list(turns)
        self.calls = 0

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        """Return the next scripted turn, or a closing message when none are left."""
        self.calls += 1
        if self._turns:
            return self._turns.pop(0)
        return ModelTurn(content="Done.")


def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Describe tools in the OpenAI function-calling format that vLLM accepts.

    Args:
        tools: The workflow's tools.

    Returns:
        One {"type": "function", "function": {...}} entry per tool.
    """
    described = []
    for tool in tools:
        properties: dict[str, Any] = {}
        for param in tool.params:
            schema: dict[str, Any] = {"type": param.type}
            if param.description:
                schema["description"] = param.description
            if param.enum is not None:
                schema["enum"] = param.enum
            properties[param.name] = schema
        required = [param.name for param in tool.params if param.required]
        described.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            }
        )
    return described
