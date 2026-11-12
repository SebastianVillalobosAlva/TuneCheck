"""The orchestrator's failure handling at TRAINING_FAILED (plan section 4).

When a training job fails, the orchestrator picks one legal next step:

- retry: train again on the same model, at most max_retries times per model.
- smaller_model: switch to the next smaller supported model and go back to
  PREFLIGHT, which must pass again (hard rule 1). Only for a candidate trained
  in this run, since an existing adapter belongs to its own base model.
- stop: end the run in FAILED, with the reason saved.

Code works out which options are open, and a chooser picks one of them. The
default chooser, rule_choice, is a fixed rule. The orchestrator agent's model
plugs in as another chooser once the team picks the hosted model (an open
decision in AGENTS.md). A choice that is not one of the open options ends the
run in FAILED, so no chooser can go past the retry limit or pick a move the
state machine does not allow.

TRAINING says what went wrong through its outputs on the move to
TRAINING_FAILED, for example {"failure_kind": "out_of_memory"}. Any other kind,
or none, counts as a plain error.

What each decision was based on is saved in TRAINING_FAILED's outputs:
the decision, the model that failed, the failure kind, and the retries used on
that model. The next TRAINING_FAILED reads the retry count back from there.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, get_args

from tunecheck.contracts import RunConfig
from tunecheck.contracts.run import SupportedBaseModel
from tunecheck.platform.database import Usage
from tunecheck.platform.handlers import CONFIG_KEY, Handler, RunContext, Step
from tunecheck.platform.states import State

logger = logging.getLogger(__name__)

Option = Literal["retry", "smaller_model", "stop"]

OUT_OF_MEMORY: str = "out_of_memory"
ERROR: str = "error"
MAX_TRAINING_RETRIES: int = 2

_NEXT_STATE: dict[str, State] = {
    "retry": State.TRAINING,
    "smaller_model": State.PREFLIGHT,
    "stop": State.FAILED,
}

# The supported list in RunConfig, smallest first.
_MODELS_BY_SIZE: tuple[str, ...] = get_args(SupportedBaseModel)


def _smaller_model(
    config: RunConfig,
) -> str | None:
    """The next smaller supported model, or None if there is none or it cannot be used."""
    if config.candidate.source != "train":
        return None
    index = _MODELS_BY_SIZE.index(config.base_model)
    return _MODELS_BY_SIZE[index - 1] if index > 0 else None


def _failure_kind(
    run: RunContext,
) -> str:
    """What TRAINING said went wrong. Anything but a known kind is a plain error."""
    kind = run.outputs.get(State.TRAINING, {}).get("failure_kind")
    return OUT_OF_MEMORY if kind == OUT_OF_MEMORY else ERROR


def _retries_used(
    run: RunContext,
    base_model: str,
) -> int:
    """Retries already spent on this model. Switching model starts the count again."""
    last = run.outputs.get(State.TRAINING_FAILED, {})
    if last.get("base_model") != base_model:
        return 0
    used = last.get("retries_used", 0)
    if type(used) is not int or used < 0:
        raise ValueError(f"TRAINING_FAILED saved retries_used={used!r}, not an int of 0 or more")
    return used


@dataclass(frozen=True)
class TrainingFailure:
    """What a chooser is told about a failed training job.

    Attributes:
        base_model: The model the job failed on.
        failure_kind: OUT_OF_MEMORY or ERROR.
        retries_used: Retries already spent on base_model.
        max_retries: Most retries allowed per model.
        smaller_model: The model smaller_model would switch to, or None.
        open_options: The options a chooser may pick. "stop" is always one.
    """

    base_model: str
    failure_kind: str
    retries_used: int
    max_retries: int
    smaller_model: str | None
    open_options: tuple[Option, ...]


Chooser = Callable[[TrainingFailure], Option]


def describe_failure(
    run: RunContext,
    max_retries: int,
) -> TrainingFailure:
    """Work out, in code, what failed and which options are open.

    Args:
        run: The run at TRAINING_FAILED. Its config must be set.
        max_retries: Most retries allowed per model.

    Returns:
        The facts a chooser picks from.
    """
    base_model = run.config.base_model
    used = _retries_used(run, base_model)
    smaller = _smaller_model(run.config)
    options: list[Option] = []
    if used < max_retries:
        options.append("retry")
    if smaller is not None:
        options.append("smaller_model")
    options.append("stop")
    return TrainingFailure(
        base_model, _failure_kind(run), used, max_retries, smaller, tuple(options)
    )


def rule_choice(
    failure: TrainingFailure,
) -> Option:
    """The default chooser: a fixed rule, used until the agent's model is picked.

    Out of memory: the same model would run out again, so switch to a smaller
    one, or stop if there is none. Any other error: retry while retries are
    left, then stop.
    """
    if failure.failure_kind == OUT_OF_MEMORY:
        return "smaller_model" if "smaller_model" in failure.open_options else "stop"
    return "retry" if "retry" in failure.open_options else "stop"


def _stop_reason(
    failure: TrainingFailure,
) -> str:
    """Why the run stopped, for the saved move."""
    if failure.failure_kind == OUT_OF_MEMORY and failure.smaller_model is None:
        why = "no smaller supported model to try"
    elif failure.retries_used >= failure.max_retries:
        why = f"retries used up ({failure.retries_used} of {failure.max_retries})"
    else:
        why = "the orchestrator chose to stop"
    return f"stopped after {failure.failure_kind} on {failure.base_model}: {why}"


def _step_for(
    config: RunConfig,
    failure: TrainingFailure,
    choice: Option,
) -> Step:
    """Turn an allowed choice into the move and the outputs saved with it."""
    used = failure.retries_used + (1 if choice == "retry" else 0)
    outputs: dict[str, Any] = {
        "decision": choice,
        "base_model": failure.base_model,
        "failure_kind": failure.failure_kind,
        "retries_used": used,
    }
    if choice == "retry":
        reason = f"retry {used} of {failure.max_retries} on {failure.base_model}"
        reason += f" after {failure.failure_kind}"
    elif choice == "smaller_model":
        smaller = config.model_dump(mode="json") | {"base_model": failure.smaller_model}
        outputs[CONFIG_KEY] = RunConfig.model_validate(smaller).model_dump(mode="json")
        reason = (
            f"switched from {failure.base_model} to {failure.smaller_model} after "
            f"{failure.failure_kind}; preflight must pass again"
        )
    else:
        reason = _stop_reason(failure)
    return Step(_NEXT_STATE[choice], reason, Usage(), outputs)


def training_failed_handler(
    max_retries: int = MAX_TRAINING_RETRIES,
    choose: Chooser = rule_choice,
) -> Handler:
    """Build the TRAINING_FAILED handler.

    Args:
        max_retries: Most retries allowed per model. 0 means never retry.
        choose: Picks one of the open options. Defaults to rule_choice.

    Returns:
        A handler that moves to TRAINING, PREFLIGHT, or FAILED.

    Raises:
        ValueError: If max_retries is not an int of 0 or more.
    """
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError(f"max_retries must be an int of 0 or more, got {max_retries!r}")

    def handler(
        run: RunContext,
    ) -> Step:
        if run.config is None:
            return Step(State.FAILED, "TRAINING_FAILED reached with no run config", Usage())
        failure = describe_failure(run, max_retries)
        choice = choose(failure)
        if choice not in failure.open_options:
            reason = f"orchestrator chose {choice!r}, not one of {list(failure.open_options)}"
            return Step(State.FAILED, reason, Usage(), {"decision": "refused"})
        logger.info(f"run {run.run_id}: TRAINING_FAILED chose {choice}")
        return _step_for(run.config, failure, choice)

    return handler
