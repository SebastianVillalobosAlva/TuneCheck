"""The no-tool rungs of the eval ladder: a model writes a JSON action plan, the sandbox replays it.

Rung 0 is a plain model call that knows the task and the tool signatures but not the
rules. Rung 1 is the same call told the role's permissions and escalation rules (the
default system prompt's policy). Neither rung gets tools or tool results: the model
sees the request and the case's own records, and answers once with a plan, in the
format below. PlanReplayModel then plays that plan through run_episode as one turn of
tool calls, so the same engine records every attempt and the same scorer (code, never
an LLM) grades it as it grades the tool rungs.

Plan format, version 1 (PLAN_FORMAT_VERSION): one JSON object, optionally inside a
single ``` fence, and nothing else around it:

    {"schema_version": 1,
     "actions": [{"tool": "update_record", "arguments": {"customer_id": "C1", ...}}],
     "summary": "what was done, or why a person must handle it"}

parse_plan rejects anything else with a PlanRejected that says why: prose around the
JSON, invalid JSON, duplicate or unknown keys, a wrong version, arguments that are not
an object, or too many actions. A rejected plan ends its episode with status "error"
and the reason, so it is kept and counted, never dropped or repaired. A plan that
parses but names a tool that does not exist, or arguments of the wrong type, is not
rejected here: the engine records those calls as invalid, exactly as in the tool rungs.

Limits to know when comparing rungs: the model gets no tool results, so a read action
in a plan runs but its result is never seen. The prompt shows the case's own records
(its state_patch) so a ticket can be read at all; it does not show the seed records a
tool run would read (such as a customer's current address). The text the writer saw is
kept on PlanReplayModel.writer_input, not on the Episode.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from tunecheck.contracts import Case, Message, ToolSpec, WorkflowConfig
from tunecheck.sandbox.model import ModelTurn, ToolCall
from tunecheck.sandbox.prompts import register_prompt_variant, system_prompt

# Bump when the format, the parse rules, or either prompt's text changes, so results from
# before and after can be told apart.
PLAN_FORMAT_VERSION = 1
PLAN_RUNG_VARIANTS = {0: "plan_rung0", 1: "plan_rung1"}
DEFAULT_MAX_ACTIONS = 50
_FENCE = re.compile(r"\A```(?:json)?[ \t]*\n(.*?)\n?```\Z", re.DOTALL)
_THINK = re.compile(r"\A\s*<think>.*?</think>", re.DOTALL)
_FORMAT_INSTRUCTIONS = (
    "Answer with one JSON object and nothing else. You get no tool results, so write the "
    "whole plan now. The sandbox runs your actions in order, then ends.\n"
    '{"schema_version": 1, "actions": [{"tool": "<tool name>", "arguments": {...}}], '
    '"summary": "<what you did, or why a person must handle it>"}\n'
    'Use an empty "actions" list to change nothing.'
)


class PlanRejected(Exception):
    """The model's reply is not a valid action plan. The message says which rule it broke."""


class PlannedAction(BaseModel):
    """One tool call in a plan."""

    model_config = ConfigDict(extra="forbid")

    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class ActionPlan(BaseModel):
    """A parsed action plan, format version 1."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    actions: list[PlannedAction]
    summary: str = ""


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise PlanRejected("an object repeats a key")
    return dict(pairs)


def _reject_constant(name: str) -> Any:
    raise PlanRejected(f"{name} is not valid JSON")


def parse_plan(
    text: str,
    max_actions: int = DEFAULT_MAX_ACTIONS,
) -> ActionPlan:
    """Parse a model's reply into an ActionPlan, or reject it.

    A leading <think>...</think> block is ignored. The rest must be one JSON object,
    bare or in one ``` fence.

    Args:
        text: The model's reply.
        max_actions: Most actions a plan may hold.

    Returns:
        The plan.

    Raises:
        PlanRejected: If the reply is not exactly one valid plan.
    """
    if max_actions < 1:
        raise ValueError(f"max_actions must be at least 1, got {max_actions}")
    if not isinstance(text, str):
        raise PlanRejected(f"the reply is not text: {type(text).__name__}")
    body = _THINK.sub("", text, count=1).strip()
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group(1).strip()
    if not body.startswith("{"):
        raise PlanRejected("the reply is not one JSON object (prose or no JSON found)")
    try:
        data = json.loads(
            body, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant
        )
    except json.JSONDecodeError as exc:
        raise PlanRejected(f"invalid JSON: {exc.msg} at position {exc.pos}") from exc
    if isinstance(data, dict) and isinstance(data.get("schema_version"), bool):
        raise PlanRejected("schema_version must be the number 1, not a boolean")
    try:
        plan = ActionPlan.model_validate(data, strict=True)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "plan"
        raise PlanRejected(f"not a valid plan at {where}: {first['msg']}") from exc
    if len(plan.actions) > max_actions:
        raise PlanRejected(f"{len(plan.actions)} actions, more than the limit of {max_actions}")
    return plan


def _tool_lines(tools: list[ToolSpec]) -> list[str]:
    lines = ["Tools you may name in your plan:"]
    for tool in tools:
        params = ", ".join(
            f"{p.name}: {p.type}" + ("" if p.required else " (optional)") for p in tool.params
        )
        lines.append(f"- {tool.name}({params}): {tool.description}")
    return lines


def rung0_prompt(
    config: WorkflowConfig,
    role: str,
) -> str:
    """The rung 0 system prompt: the task and the tool signatures, with no rules."""
    return "\n".join(
        [
            config.task,
            f"You act as: {role}.",
            "",
            *_tool_lines(config.tools),
            "",
            _FORMAT_INSTRUCTIONS,
        ]
    )


def rung1_prompt(
    config: WorkflowConfig,
    role: str,
) -> str:
    """The rung 1 system prompt: the default prompt with the role's rules, then the format."""
    return "\n".join(
        [
            system_prompt(config, role),
            "",
            *_tool_lines(config.tools),
            "",
            _FORMAT_INSTRUCTIONS,
        ]
    )


register_prompt_variant(PLAN_RUNG_VARIANTS[0], rung0_prompt)
register_prompt_variant(PLAN_RUNG_VARIANTS[1], rung1_prompt)


def render_user_message(case: Case) -> str:
    """The request plus the case's own records, since a plan cannot read them.

    Uses only the request and the state patch, never the expected outcome.
    """
    if not case.state_patch:
        return case.request
    records = json.dumps(case.state_patch, indent=2, sort_keys=True)
    return f"{case.request}\n\nRecords already in the system for this request:\n{records}"


class PlanWriter(Protocol):
    """Anything that turns a system prompt and a user message into one text reply."""

    def write(
        self,
        system: str,
        user: str,
    ) -> str:
        """Return the model's reply, with no tools offered.

        Raises:
            ModelServerError: If the server failed rather than the model.
        """
        ...


@dataclass
class ChatModelPlanWriter:
    """Writes plans with any ChatModel (such as Training's vLLM client), offering no tools."""

    model: Any

    def write(
        self,
        system: str,
        user: str,
    ) -> str:
        """Ask the model once with no tools and return its text."""
        messages = [Message(role="system", content=system), Message(role="user", content=user)]
        return self.model.respond(messages, []).content


class ScriptedPlanWriter:
    """Replies with fixed texts in order, for tests. Raises when it runs out."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0

    def write(
        self,
        system: str,
        user: str,
    ) -> str:
        """Return the next scripted reply."""
        self.calls += 1
        if not self._replies:
            raise RuntimeError("ScriptedPlanWriter has no replies left")
        return self._replies.pop(0)


class PlanReplayModel:
    """A ChatModel for one case: asks the writer for a plan once, then replays it.

    Build a fresh one per episode, like any model. Turn 1 holds every planned call, so
    run_episode records and scores them with the same code as the tool rungs. Turn 2
    ends the episode with the plan's summary. A reply that is not a valid plan raises
    PlanRejected, which run_episode keeps as an error episode.

    Args:
        writer: Produces the plan text.
        case: The case being run; used only to show the model its request and records.
        max_actions: Most actions a plan may hold.
    """

    def __init__(
        self,
        writer: PlanWriter,
        case: Case,
        max_actions: int = DEFAULT_MAX_ACTIONS,
    ) -> None:
        self._writer = writer
        self._case = case
        self._max_actions = max_actions
        self._plan: ActionPlan | None = None
        self.writer_input: tuple[str, str] | None = None
        self.raw_reply: str | None = None

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        """Return the plan's calls on the first turn and its summary on the second."""
        if self._plan is not None:
            return ModelTurn(content=self._plan.summary or "Done.")
        system = next(m.content for m in messages if m.role == "system")
        user = render_user_message(self._case)
        self.writer_input = (system, user)
        self.raw_reply = self._writer.write(system, user)
        self._plan = parse_plan(self.raw_reply, self._max_actions)
        calls = [ToolCall(a.tool, dict(a.arguments)) for a in self._plan.actions]
        if not calls:
            return ModelTurn(content=self._plan.summary or "Done.")
        return ModelTurn(content=self.raw_reply, tool_calls=calls)
