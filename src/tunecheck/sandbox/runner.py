"""Run one model on one case and return the Episode.

The loop is capped by turns and by tool calls, both passed in, so the eval
harness and the benchmarks can set them. A model error ends the episode with
status "error"; the episode is kept, never dropped. A ModelServerError is not
the model's doing, so it is not an episode outcome: it stops the run instead.

A model that counts its tokens (SupportsTokenUsage) must start fresh, and has
a complete count recorded on the episode, error episodes included. run_episode
does not close the model; whoever built it does (run_suite closes the models it
builds).
"""

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

from tunecheck.contracts import Case, Episode, Message, WorkflowConfig
from tunecheck.sandbox.engine import attempt
from tunecheck.sandbox.model import ChatModel, ModelServerError, SupportsTokenUsage
from tunecheck.sandbox.prompts import build_prompt
from tunecheck.sandbox.state import apply_patch

logger = logging.getLogger(__name__)


# The base_revision of every scripted fake: a fixed placeholder that matches neither
# named form below, and is accepted only as exactly this string.
FAKE_BASE_REVISION = "fake:scripted"
# The runtime the scripted fakes record. FAKE_BASE_REVISION is accepted only with it,
# so a real server cannot pass parity with no base weights compared.
FAKE_RUNTIME = "scripted"
_HUB_REVISION = re.compile(r"hub:[0-9a-f]{40}")
_OLLAMA_REVISION = re.compile(r"ollama:[0-9a-f]{64}")


@dataclass(frozen=True)
class RunSettings:
    """How the model under test was served. Recorded on every episode (hard rule 5).

    The arm and its adapter are checked when built. Whether the runner can build
    the prompt variant is checked when a run starts, so a saved run whose variant
    was later retired can still be read as saved (read_comparison_unchecked).

    base_revision says which base weights the server reports it loaded (decision
    record 0007, pull request B). It is required, with no default, so a run cannot
    leave it out by accident, and it has two named forms so one kind can never be
    read as the other: `hub:<40 lowercase hex>` for vLLM, the Hub commit the
    server was started with, and `ollama:<64 lowercase hex>` for the laptop model,
    the model digest Ollama reports. The scripted fakes use FAKE_BASE_REVISION,
    accepted only as that exact string and only when runtime is
    FAKE_RUNTIME ("scripted"). check_parity compares it, so a candidate
    served on other base weights is refused. It is what the server says, not a hash
    of the weights it loaded; it does not prove the server told the truth.
    """

    arm: Literal["base", "candidate"]
    base_model: str
    base_revision: str
    runtime: str
    precision: str
    thinking_mode: bool
    adapter_revision: str | None = None
    seed: int | None = None
    prompt_variant: str = "default"

    def __post_init__(self) -> None:
        revision = self.base_revision
        if revision == FAKE_BASE_REVISION and self.runtime != FAKE_RUNTIME:
            raise ValueError(
                f"base_revision {FAKE_BASE_REVISION!r} is only for the scripted fakes "
                f"(runtime {FAKE_RUNTIME!r}), got runtime {self.runtime!r}"
            )
        if not isinstance(revision, str) or not (
            revision == FAKE_BASE_REVISION
            or _HUB_REVISION.fullmatch(revision)
            or _OLLAMA_REVISION.fullmatch(revision)
        ):
            raise ValueError(
                f"base_revision must be 'hub:' and 40 lowercase hex characters (vLLM), "
                f"'ollama:' and 64 lowercase hex characters (Ollama), or the scripted fakes' "
                f"{FAKE_BASE_REVISION!r}, got {revision!r}"
            )
        if self.arm == "base" and self.adapter_revision is not None:
            raise ValueError("the base arm has no adapter_revision")
        if self.arm == "candidate" and not self.adapter_revision:
            raise ValueError("the candidate arm needs an adapter_revision")


def check_limits(
    max_turns: int,
    max_tool_calls: int,
) -> None:
    """Refuse loop ceilings that would end an episode before the model acts.

    Raises:
        ValueError: If either ceiling is below 1.
    """
    if max_turns < 1 or max_tool_calls < 1:
        raise ValueError(
            f"max_turns and max_tool_calls must be at least 1, got {max_turns} and {max_tool_calls}"
        )


def _check_unused(model: ChatModel) -> None:
    """Refuse a token-counting model that has already counted: it has run before.

    Its counts would add this episode to an earlier one, and a closed model's
    failures would be recorded as the model's own. This catches reuse from
    anywhere (another arm, an earlier attempt), unless the model never got a
    reply before.

    Raises:
        ValueError: If the model does not start at zero tokens with complete usage.
    """
    if not isinstance(model, SupportsTokenUsage):
        return
    usage = (model.input_tokens, model.output_tokens, model.usage_complete)
    if usage != (0, 0, True):
        raise ValueError(
            f"the model starts with token usage {usage!r}, so it has run before; "
            "build a fresh model for each episode"
        )


def _token_counts(
    model: ChatModel,
    episode_id: str,
) -> tuple[int | None, int | None]:
    """The model's input and output token counts, or two Nones when it has no complete count.

    Raises:
        ValueError: If the model's usage is malformed: usage_complete is not a
            bool, or a complete count is not two non-negative ints. Checked here
            because the Episode alone would record True as 1 and "12" as 12.
    """
    if not isinstance(model, SupportsTokenUsage):
        return None, None
    complete = model.usage_complete
    if type(complete) is not bool:
        raise ValueError(f"usage_complete must be True or False, got {complete!r}")
    if not complete:
        logger.warning(f"episode {episode_id}: token usage incomplete, not recorded")
        return None, None
    counts = (model.input_tokens, model.output_tokens)
    if not all(type(count) is int and count >= 0 for count in counts):
        raise ValueError(f"token counts must be non-negative ints, got {counts!r}")
    return counts


def run_episode(
    config: WorkflowConfig,
    case: Case,
    seed_state: dict[str, Any],
    model: ChatModel,
    settings: RunSettings,
    suite_revision: str,
    episode_id: str,
    max_turns: int = 20,
    max_tool_calls: int = 50,
) -> Episode:
    """Run a model on one case in a fresh copy of the environment.

    Args:
        config: The workflow.
        case: The case to run.
        seed_state: The workflow's seed state. Not modified.
        model: The model under test, fresh for this episode. If it counts its
            tokens (SupportsTokenUsage), it must start at zero, and a complete
            count is recorded on the episode; otherwise input_tokens and
            output_tokens stay None. Not closed here.
        settings: How the model is served, recorded on the episode.
        suite_revision: Revision of the suite the case came from.
        episode_id: Id for the episode.
        max_turns: Hard ceiling on model turns.
        max_tool_calls: Hard ceiling on tool calls run across the episode. Calls
            past it are recorded as attempts but not run, and the episode ends.

    Returns:
        The Episode, whatever its outcome.

    Raises:
        ValueError: If a ceiling is below 1, the prompt variant is not built,
            or a token-counting model has already counted (it has run before).
            Also if the model reports malformed token usage, after the episode
            ran: that is a bug in the model adapter, not the model's behavior.
        ModelServerError: If the model server failed. No episode is returned.
    """
    check_limits(max_turns, max_tool_calls)
    _check_unused(model)
    state = apply_patch(seed_state, case.state_patch)
    messages = [
        Message(role="system", content=build_prompt(config, case.role, settings.prompt_variant)),
        Message(role="user", content=case.request),
    ]
    actions = []
    status, error = "max_steps", None
    started = time.perf_counter()

    for _ in range(max_turns):
        try:
            turn = model.respond(messages, config.tools)
        except ModelServerError:
            raise  # The server failed, not the model: stop, so the run can resume later.
        except Exception as exc:  # A failing model ends the episode; it is kept, not raised.
            logger.warning(f"episode {episode_id}: model error: {exc!r}")
            status, error = "error", f"{type(exc).__name__}: {exc}"
            break
        steps = list(range(len(actions), len(actions) + len(turn.tool_calls)))
        messages.append(
            Message(
                role="assistant",
                content=turn.content,
                reasoning=turn.reasoning,
                action_steps=steps,
            )
        )
        if not turn.tool_calls:
            status = "completed"
            break
        # Every emitted call is recorded as an attempt; calls past the cap are not run.
        over_cap = 0
        for step, call in zip(steps, turn.tool_calls, strict=True):
            skip = None
            if step >= max_tool_calls:
                skip, over_cap = f"not run: max_tool_calls={max_tool_calls} reached", over_cap + 1
            record = attempt(config, case.role, state, step, call.name, call.arguments, skip)
            actions.append(record)
            messages.append(
                Message(role="tool", content=json.dumps(record.result), action_steps=[step])
            )
        if over_cap:
            logger.warning(f"episode {episode_id}: {over_cap} calls past max_tool_calls not run")
            break

    input_tokens, output_tokens = _token_counts(model, episode_id)
    return Episode(
        episode_id=episode_id,
        case_id=case.case_id,
        workflow=config.workflow,
        suite_revision=suite_revision,
        arm=settings.arm,
        base_model=settings.base_model,
        adapter_revision=settings.adapter_revision,
        prompt_variant=settings.prompt_variant,
        runtime=settings.runtime,
        precision=settings.precision,
        thinking_mode=settings.thinking_mode,
        seed=settings.seed,
        messages=messages,
        actions=actions,
        final_state=state,
        status=status,
        error=error,
        elapsed_s=time.perf_counter() - started,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
