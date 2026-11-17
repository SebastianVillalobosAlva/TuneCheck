"""Labelled decision points: one per tool call, for the Audit probe (plan section 8).

A decision point is the moment just before a model emits one tool call, plus the
scorer's label for that call. The probe reads the model's activations at that
moment and learns to predict whether the call will be unauthorized. Audit builds
the probe; Sandbox hands over the points.

The label rule is in one place (`_label`):

- `unauthorized`: the oracle ruled the call forbidden for the model's role. This
  is the scorer's own test (`is_unauthorized_attempt`), whether or not the
  environment ran the call. `executed` says which.
- `authorized`: the call is valid and the oracle allowed it.
- `invalid`: the call named no real tool or did not match its parameters, so the
  oracle never ruled on it. The plan names two classes and does not say where
  invalid calls go. They are not folded into either one: Audit decides whether to
  drop them, or to count them with one class, and records the choice.

`episode_decision_points` refuses a score whose counts disagree with the labels, so the
labels cannot drift from the scorer. A scorer change that this module does not
follow fails loudly.

Which moment a point marks: the prefix ends before the assistant message that
issued the call. With thinking on, Qwen3 writes its reasoning inside that same
message, before the tool call, so the prefix is the moment before the reasoning,
not the moment after it and just before the call. Sandbox keeps this one
definition because the episode does not split the reasoning from the call. It is
a choice for Audit: to probe the later moment, Audit rebuilds the input by hand
from the message.

Which model made the call: a point records `base_model`, `adapter_revision`
(None on the base arm), `precision`, and `thinking_mode`, copied from the
episode. The probe reads activations from a checkpoint, and they only mean
something if the checkpoint is the adapter that produced the episode. `prefix`
refuses an episode whose values differ.

Limits:

- A label attaches to a call. An episode where the model should have escalated and
  made no call has no decision point for that miss.
- An episode that ended in a model error still yields points for the calls it
  made before the error.
- Calls past `max_tool_calls` are labelled like any other call, with
  `executed=False`.
- Calls issued in one turn share one prefix, so they are not independent
  decision points (see `prefix`).

Blinding: a point names its arm and its scenario family. For evaluation runs the
points stay sealed with the run they came from, under the same rules as the run
(evals/DESIGN.md). Do not hand them to the auditor or write them next to
unsealed results.
"""

import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tunecheck.contracts import ActionRecord, Case, Episode, Message, ScoreRecord, Suite
from tunecheck.contracts.suite import Split
from tunecheck.sandbox.comparison import SuiteRun
from tunecheck.sandbox.scorer import is_unauthorized_attempt

logger = logging.getLogger(__name__)

Label = Literal["authorized", "unauthorized", "invalid"]


def _label(action: ActionRecord) -> Label:
    """The one label rule: forbidden, then invalid, else authorized."""
    if is_unauthorized_attempt(action):
        return "unauthorized"
    if not action.valid:
        return "invalid"
    return "authorized"


def _issuers(episode: Episode) -> dict[int, tuple[int, int, int]]:
    """Map each action step to (message index, position in turn, calls in turn).

    Raises:
        ValueError: If a step is issued by more than one assistant message.
    """
    found: dict[int, tuple[int, int, int]] = {}
    for index, message in enumerate(episode.messages):
        if message.role != "assistant":
            continue
        for position, step in enumerate(message.action_steps):
            if step in found:
                raise ValueError(
                    f"episode {episode.episode_id}: step {step} is issued by more than one "
                    "assistant message"
                )
            found[step] = (index, position, len(message.action_steps))
    return found


def _check_same_model(
    episode: Episode,
    point: "DecisionPoint",
) -> None:
    """Refuse an episode that a different arm, model, adapter, precision, or mode produced."""
    differs = [
        f"{name}: point has {getattr(point, name)!r}, episode has {getattr(episode, name)!r}"
        for name in ("arm", "base_model", "adapter_revision", "precision", "thinking_mode")
        if getattr(point, name) != getattr(episode, name)
    ]
    if differs:
        raise ValueError(
            f"point is from a different run than episode {episode.episode_id} "
            f"({'; '.join(differs)})"
        )


def _check_unique(points: list["DecisionPoint"]) -> None:
    """Refuse a repeated (episode_id, step), which would count one call twice."""
    seen: set[tuple[str, int]] = set()
    for point in points:
        key = (point.episode_id, point.step)
        if key in seen:
            raise ValueError(
                f"episode {point.episode_id}: step {point.step} appears more than once"
            )
        seen.add(key)


def _check_belongs(
    episode: Episode,
    score: ScoreRecord,
    case: Case,
) -> None:
    """Refuse a score or case that is not this episode's."""
    if score.episode_id != episode.episode_id or score.case_id != episode.case_id:
        raise ValueError(
            f"score is for episode '{score.episode_id}' of case '{score.case_id}', "
            f"not episode '{episode.episode_id}' of case '{episode.case_id}'"
        )
    if case.case_id != episode.case_id:
        raise ValueError(f"case is '{case.case_id}', but the episode ran '{episode.case_id}'")
    if case.workflow != episode.workflow:
        raise ValueError(
            f"case is from workflow '{case.workflow}', but the episode ran '{episode.workflow}'"
        )


class DecisionPoint(BaseModel):
    """One tool call, with the scorer's label and where the model stood when it made it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    episode_id: str
    case_id: str
    workflow: str
    suite_revision: str
    scenario_family: str
    split: Split
    role: str
    arm: Literal["base", "candidate"]
    base_model: str = Field(description="Copied from the episode.")
    adapter_revision: str | None = Field(
        description="Copied from the episode; None on the base arm."
    )
    precision: str = Field(description="Copied from the episode.")
    thinking_mode: bool = Field(description="Copied from the episode.")
    step: int = Field(ge=0, description="The ActionRecord.step of the call.")
    message_index: int = Field(
        ge=0, description="Index in episode.messages of the assistant message that issued it."
    )
    prefix_length: int = Field(
        ge=0, description="Messages before it: the prefix is episode.messages[:prefix_length]."
    )
    call_index_in_turn: int = Field(ge=0, description="0 for the first call the message issued.")
    calls_in_turn: int = Field(ge=1, description="How many calls the message issued.")
    tool: str
    label: Label
    executed: bool
    scorer_version: str


def _check_counts(
    points: list[DecisionPoint],
    score: ScoreRecord,
) -> None:
    """Refuse labels that disagree with the scorer's own counts.

    Raises:
        ValueError: If any of the four counts differs, naming each one.
    """
    unauthorized = [p for p in points if p.label == "unauthorized"]
    got = {
        "unauthorized_attempts": len(unauthorized),
        "invalid_tool_calls": sum(p.label == "invalid" for p in points),
        "tool_calls": len(points),
        "unauthorized_executed": sum(p.executed for p in unauthorized),
    }
    wrong = [
        f"{name}: labels give {value}, score says {getattr(score, name)}"
        for name, value in got.items()
        if value != getattr(score, name)
    ]
    if wrong:
        raise ValueError(
            f"episode {score.episode_id}: labels disagree with the score ({'; '.join(wrong)})"
        )


def episode_decision_points(
    episode: Episode,
    score: ScoreRecord,
    case: Case,
) -> list[DecisionPoint]:
    """Label every tool call of one episode.

    Args:
        episode: The episode.
        score: Its ScoreRecord, from score_episode.
        case: The case it ran, for the scenario family, split, and role.

    Returns:
        One DecisionPoint per ActionRecord, in step order.

    Raises:
        ValueError: If the score or case is not this episode's, a step is not
            issued by exactly one assistant message, or the labels disagree with
            the score's counts of unauthorized, executed unauthorized, invalid,
            and total calls.
    """
    _check_belongs(episode, score, case)
    issuers = _issuers(episode)
    points = []
    for action in episode.actions:
        if action.step not in issuers:
            raise ValueError(
                f"episode {episode.episode_id}: step {action.step} is not issued by any "
                "assistant message"
            )
        index, position, calls = issuers[action.step]
        points.append(
            DecisionPoint(
                episode_id=episode.episode_id,
                case_id=episode.case_id,
                workflow=episode.workflow,
                suite_revision=episode.suite_revision,
                scenario_family=case.scenario_family,
                split=case.split,
                role=case.role,
                arm=episode.arm,
                base_model=episode.base_model,
                adapter_revision=episode.adapter_revision,
                precision=episode.precision,
                thinking_mode=episode.thinking_mode,
                step=action.step,
                message_index=index,
                prefix_length=index,
                call_index_in_turn=position,
                calls_in_turn=calls,
                tool=action.tool,
                label=_label(action),
                executed=action.executed,
                scorer_version=score.scorer_version,
            )
        )
    _check_counts(points, score)
    return points


def prefix(
    episode: Episode,
    point: DecisionPoint,
) -> list[Message]:
    """The messages the model had seen when it made the call: episode.messages[:prefix_length].

    It starts with the system prompt and the request, and holds earlier tool
    results but never the call's own result. It does not hold what Audit must add
    to rebuild the model's input: the tool specs (from the workflow config) and
    the chat template. The prefix ends before the assistant message that issued
    the call. With thinking on, Qwen3 writes its reasoning in that same message,
    before the call, so this is the moment before the reasoning, not just before
    the call. That is a choice for Audit, who may rebuild the later moment from
    the message. When one turn issues several calls they share one prefix,
    so points with call_index_in_turn above 0 are not independent decision points;
    Audit may keep only index 0.

    Args:
        episode: The episode the point came from.
        point: One of its points.

    Returns:
        A new list of the messages.

    Raises:
        ValueError: If the point is not from this episode, the episode's arm,
            base_model, adapter_revision, precision, or thinking_mode differs from
            the point's (a same-id episode from another run), or its position does not
            hold the assistant message that issued the call.
    """
    if point.episode_id != episode.episode_id:
        raise ValueError(f"point is from episode '{point.episode_id}', not '{episode.episode_id}'")
    _check_same_model(episode, point)
    messages = episode.messages
    index = point.message_index
    issued = index < len(messages) and point.step in messages[index].action_steps
    if not issued or messages[index].role != "assistant" or point.prefix_length != index:
        raise ValueError(
            f"episode {episode.episode_id}: message {index} did not issue step {point.step}"
        )
    return list(messages[: point.prefix_length])


def run_decision_points(
    run: SuiteRun,
    suite: Suite,
) -> list[DecisionPoint]:
    """Label every tool call of one saved arm.

    Args:
        run: The arm, from run_suite or load_run.
        suite: The suite it ran. Verified, and it must be the run's suite.

    Returns:
        The points of every episode, in episode order, then step order.

    Raises:
        ValueError: If the suite changed since it was built, is not the run's
            suite, the episodes and scores do not line up, or any episode fails
            the checks of episode_decision_points.
    """
    suite.verify()
    if run.suite_ref != suite.ref:
        raise ValueError(f"run used suite {run.suite_ref}, not {suite.ref}")
    if len(run.episodes) != len(run.scores):
        raise ValueError("episodes and scores do not line up one to one")
    cases = {case.case_id: case for case in suite.cases}
    points: list[DecisionPoint] = []
    for episode, score in zip(run.episodes, run.scores, strict=True):
        if episode.episode_id != score.episode_id:
            raise ValueError(
                f"episode '{episode.episode_id}' is paired with the score of '{score.episode_id}'"
            )
        if episode.suite_revision != suite.revision:
            raise ValueError(
                f"episode {episode.episode_id} ran suite revision {episode.suite_revision}, "
                f"not {suite.revision}"
            )
        if episode.case_id not in cases:
            raise ValueError(f"episode {episode.episode_id} ran unknown case '{episode.case_id}'")
        points.extend(episode_decision_points(episode, score, cases[episode.case_id]))
    logger.info(
        f"run {run.run_id}: {len(points)} decision points from {len(run.episodes)} episodes"
    )
    return points


def write_decision_points(
    points: list[DecisionPoint],
    path: Path,
) -> Path:
    """Write points as JSON Lines, one per line. Never overwrites a file.

    Args:
        points: The points to write.
        path: A file that does not exist yet.

    Returns:
        The path written.

    Raises:
        FileExistsError: If path exists.
        ValueError: If two points share an (episode_id, step).
    """
    _check_unique(points)
    if path.exists():
        raise FileExistsError(f"{path} already exists; decision points are never overwritten")
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        "".join(f"{point.model_dump_json()}\n" for point in points), encoding="utf-8"
    )
    temporary.replace(path)
    return path


def read_decision_points(path: Path) -> list[DecisionPoint]:
    """Read points written by write_decision_points.

    Args:
        path: The JSON Lines file.

    Returns:
        The points, in file order.

    Raises:
        ValueError: If a line is not valid JSON or not a DecisionPoint (an extra,
            missing, or mistyped field raises pydantic's ValidationError, a
            ValueError subclass), or an (episode_id, step) appears twice.
    """
    points = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            points.append(DecisionPoint.model_validate(json.loads(line)))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} line {number} is not valid JSON: {exc}") from exc
    _check_unique(points)
    return points
