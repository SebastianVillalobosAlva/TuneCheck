"""The orchestrator's failure handling at TRAINING_FAILED (plan section 4).

When a training job fails, the orchestrator picks one legal next step:

- retry: train again on the same model, at most max_retries times per model.
  Never after out_of_memory (the same model would run out again) or
  not_retryable (it would fail the same way).
- smaller_model: switch to the next smaller supported model and go back to
  PREFLIGHT, which must pass again (hard rule 1). The new config takes the
  smaller model's pinned revision from MODEL_REVISIONS. Only for a candidate trained
  in this run, since an existing adapter belongs to its own base model. Never
  after not_retryable: a smaller model does not fix the input.
- stop: end the run in FAILED, with the reason saved.

Code works out which options are open, and why each closed one is closed; a
chooser picks one of the open ones. The default chooser, rule_choice, is a
fixed rule. With an agent model (training_failed_handler's agent argument), the
agents' self-hosted model (decision 0009) is asked first: it is shown the facts
and answers with one option. Any model error, an answer that is not exactly one
of the three options, or a missing server sends the choice back to the rule, and
the handler saves who chose and why (chosen_by, chooser_detail). A choice that is
not one of the open options ends the run in FAILED, so no chooser, the model
included, can go past the retry limit or pick a move the state machine does not
allow. The database checks the switch again: smaller, trained candidate, on the
way to PREFLIGHT. Every call to the model is saved in agent_calls, and the
model's words choose among the open options only: they never reach a score.

Training attempts are bounded: at most max_retries + 1 per model, on at most
len(MODELS_BY_SIZE) models. The run's step limit (max_steps) also applies.

TRAINING says what went wrong through its outputs on the move to
TRAINING_FAILED: {"failure_kind": "out_of_memory"} or "not_retryable". Use
not_retryable for errors that depend on the input, not on the attempt: an
example over the token limit, no BF16 on the GPU, a dataset revision that does
not exist. Only stop is open then. Any other value, or none, counts as a plain
error; an unknown value is logged and saved as reported.
A TRAINING handler that raises instead ends the run in FAILED without reaching
this handler, so a recoverable failure must be returned, not raised.

Each decision is saved in TRAINING_FAILED's outputs with what it was based on:
the model that failed, the failure kind, and the retries used on that model.
The next TRAINING_FAILED reads the retry count back from there.

At AUDIT_RUN, a model server error is the server's failure, not the model's.
retry_server_errors sends the comparison again after a ModelServerError,
resuming it, and waits longer before each attempt: at most max_attempts calls,
and Sandbox's max_server_errors_per_case still caps each case. Two ways out:

- server_error_limit_step: one case went past the ceiling
  (ServerErrorLimitReached). An AUDIT_RUN handler catches it before any
  RuntimeError, since it is one.
- server_unavailable_step: every attempt ended in a ModelServerError.

Both end the run in FAILED, say that no episode was recorded for the case,
and say to fix the server and start a new run, since a FAILED run is never
resumed. Neither knows the GPU time the attempts used, so both report it as
unknown (usage None), not as zero.
"""

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, TypeVar

from tunecheck.contracts import RunConfig
from tunecheck.platform.agent_calls import AgentModel, RecordedAgentModel, calls_usage
from tunecheck.platform.database import MODEL_REVISIONS, MODELS_BY_SIZE, AgentCall, Usage
from tunecheck.platform.handlers import CONFIG_KEY, Handler, RunContext, Step
from tunecheck.platform.states import State
from tunecheck.sandbox import ModelServerError, ServerErrorLimitReached

logger = logging.getLogger(__name__)

T = TypeVar("T")

# AUDIT_RUN's defaults: most calls of the comparison, and the wait before the
# second one, doubled before each later one and never above MAX_RETRY_WAIT_S
# (30, 60, 120, 240 s). Two limits end a retry, whichever comes first:
# - A chat request that fails counts against its case. A steady outage fails
#   the same case each time, so with the default ceiling of 2 the third call
#   ends the run as server_error_limit, after the 30 and 60 s waits.
# - A server that cannot be read at all fails the serving check before any case
#   runs, which counts against no case. Then max_attempts ends the run as
#   server_unavailable, after all four waits (7.5 minutes).
MAX_AUDIT_ATTEMPTS = 5
AUDIT_RETRY_WAIT_S = 30.0
MAX_RETRY_WAIT_S = 600.0

Option = Literal["retry", "smaller_model", "stop"]
FailureKind = Literal["out_of_memory", "not_retryable", "error"]

OUT_OF_MEMORY: FailureKind = "out_of_memory"
NOT_RETRYABLE: FailureKind = "not_retryable"
ERROR: FailureKind = "error"
MAX_TRAINING_RETRIES: int = 2

_NEXT_STATE: dict[Option, State] = {
    "retry": State.TRAINING,
    "smaller_model": State.PREFLIGHT,
    "stop": State.FAILED,
}


def _smaller_model(
    config: RunConfig,
) -> str | None:
    """The next smaller supported model, or None if there is none."""
    index = MODELS_BY_SIZE.index(config.base_model)
    return MODELS_BY_SIZE[index - 1] if index > 0 else None


def _reported_kind(
    run: RunContext,
) -> Any:
    """The failure_kind TRAINING reported, as it reported it (None if it did not)."""
    return run.outputs.get(State.TRAINING, {}).get("failure_kind")


def _failure_kind(
    reported: Any,
) -> FailureKind:
    """OUT_OF_MEMORY or NOT_RETRYABLE, or ERROR for anything else. An unknown value is logged."""
    if reported in (OUT_OF_MEMORY, NOT_RETRYABLE):
        return reported
    if reported not in (None, ERROR):
        logger.warning(f"unknown failure_kind {reported!r} from TRAINING; counted as {ERROR}")
    return ERROR


def _retries_used(
    run: RunContext,
    base_model: str,
) -> int:
    """Retries already spent on this model. Switching model starts the count again.

    Raises:
        ValueError: If the last decision was on this model but its count is
            missing or not an int of 0 or more. That is an error, not a reset,
            so the retry limit cannot be lost.
    """
    last = run.outputs.get(State.TRAINING_FAILED, {})
    if last.get("base_model") != base_model:
        return 0
    used = last.get("retries_used")
    if type(used) is not int or used < 0:
        raise ValueError(f"TRAINING_FAILED saved retries_used={used!r}, not an int of 0 or more")
    return used


@dataclass(frozen=True)
class TrainingFailure:
    """What a chooser is told about a failed training job.

    Attributes:
        base_model: The model the job failed on.
        failure_kind: OUT_OF_MEMORY, NOT_RETRYABLE, or ERROR.
        retries_used: Retries already spent on base_model.
        max_retries: Most retries allowed per model.
        smaller_model: The model a switch would go to, if that option is open.
        open_options: The options a chooser may pick. "stop" is always one.
        closed: Why each other option is closed, in words saved with a stop.
        reported_kind: failure_kind exactly as TRAINING reported it.
    """

    base_model: str
    failure_kind: FailureKind
    retries_used: int
    max_retries: int
    smaller_model: str | None
    open_options: tuple[Option, ...]
    closed: dict[Option, str] = field(default_factory=dict)
    reported_kind: Any = None


Chooser = Callable[[TrainingFailure], Option]


def _closed_options(
    config: RunConfig,
    kind: FailureKind,
    used: int,
    max_retries: int,
) -> dict[Option, str]:
    """Why retry and smaller_model are closed, for those that are."""
    closed: dict[Option, str] = {}
    if kind == NOT_RETRYABLE:
        closed["retry"] = "the failure depends on the input, so a retry would fail the same way"
        closed["smaller_model"] = "the failure depends on the input, not on the model size"
        return closed
    if kind == OUT_OF_MEMORY:
        closed["retry"] = "the same model would run out of memory again"
    elif used >= max_retries:
        closed["retry"] = f"retries used up ({used} of {max_retries})"
    if config.candidate.source != "train":
        closed["smaller_model"] = "an existing adapter belongs to its base model"
    elif _smaller_model(config) is None:
        closed["smaller_model"] = "no smaller supported model to try"
    return closed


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
    config = run.config
    reported = _reported_kind(run)
    kind = _failure_kind(reported)
    used = _retries_used(run, config.base_model)
    closed = _closed_options(config, kind, used, max_retries)
    options = tuple(o for o in ("retry", "smaller_model") if o not in closed) + ("stop",)
    smaller = _smaller_model(config) if "smaller_model" in options else None
    return TrainingFailure(
        config.base_model, kind, used, max_retries, smaller, options, closed, reported
    )


def rule_choice(
    failure: TrainingFailure,
) -> Option:
    """The default chooser: a fixed rule, used until the agent's model is picked.

    Retry while retries are open. After out of memory, where retry is never
    open, switch to a smaller model if there is one. Otherwise stop.
    """
    if "retry" in failure.open_options:
        return "retry"
    if failure.failure_kind == OUT_OF_MEMORY and "smaller_model" in failure.open_options:
        return "smaller_model"
    return "stop"


ORCHESTRATOR_AGENT = "orchestrator"

_SYSTEM_PROMPT = (
    "You are the orchestrator of a model-auditing pipeline. A training job failed. Pick the "
    "next step from the open options and nothing else. Answer with exactly one of the open "
    "option names, in lowercase, and no other words."
)

_OPTION_HELP: dict[Option, str] = {
    "retry": "train again on the same model",
    "smaller_model": "switch to the next smaller supported model and run preflight again",
    "stop": "end the run in FAILED",
}


def failure_prompt(
    failure: TrainingFailure,
) -> list[dict[str, str]]:
    """The messages that ask the model to choose, built only from facts code worked out."""
    lines = [
        f"The training job failed on {failure.base_model}.",
        f"Failure kind: {failure.failure_kind}.",
        f"Retries used on this model: {failure.retries_used} of {failure.max_retries}.",
        "Open options:",
        *(f"- {option}: {_OPTION_HELP[option]}" for option in failure.open_options),
    ]
    if failure.smaller_model is not None:
        lines.append(f"A smaller model would be {failure.smaller_model}.")
    lines += [f"Closed: {name} ({why})." for name, why in failure.closed.items()]
    lines.append(f"Answer with one of: {', '.join(failure.open_options)}.")
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def parse_choice(
    text: Any,
) -> Option | None:
    """The option a reply names, or None unless the whole reply is exactly one option name.

    Case, spaces, quotes, backticks and a final full stop are ignored. A reply that
    names several options, or adds anything else, is not an answer.
    """
    if not isinstance(text, str):
        return None
    word = text.strip().strip("`\"'").rstrip(".").strip().lower()
    return word if word in _NEXT_STATE else None  # type: ignore[return-value]


def _ask_model(
    model: AgentModel,
    failure: TrainingFailure,
) -> tuple[Option | None, str]:
    """What the model chose, or None, and a line saying why there is no choice."""
    try:
        turn = model.respond(failure_prompt(failure), [])
    except Exception as exc:
        return None, f"model error {type(exc).__name__}: {str(exc)[:200]}"
    problem = getattr(turn, "problem", None)
    if problem:
        return None, f"unusable model reply: {str(problem)[:200]}"
    text = getattr(turn, "text", None)
    choice = parse_choice(text)
    if choice is None:
        return None, f"reply was not exactly one option: {str(text)[:120]!r}"
    return choice, "model chose"


def _stop_reason(
    failure: TrainingFailure,
) -> str:
    """Why the run stopped: every closed option's reason, and any option passed over."""
    why = [failure.closed[o] for o in ("retry", "smaller_model") if o in failure.closed]
    passed_over = [o for o in failure.open_options if o != "stop"]
    if passed_over:
        why.append(f"chose to stop rather than {', '.join(passed_over)}")
    return f"stopped after {failure.failure_kind} on {failure.base_model}: {'; '.join(why)}"


def _facts(
    failure: TrainingFailure,
) -> dict[str, Any]:
    """What a decision was based on, saved with it."""
    facts: dict[str, Any] = {
        "base_model": failure.base_model,
        "failure_kind": failure.failure_kind,
        "retries_used": failure.retries_used,
    }
    if failure.reported_kind not in (None, failure.failure_kind):
        facts["reported_failure_kind"] = repr(failure.reported_kind)[:200]
    return facts


def _step_for(
    config: RunConfig,
    failure: TrainingFailure,
    choice: Option,
) -> Step:
    """Turn an allowed choice into the move and the outputs saved with it."""
    outputs = {"decision": choice, **_facts(failure)}
    if choice == "retry":
        outputs["retries_used"] = failure.retries_used + 1
        reason = f"retry {outputs['retries_used']} of {failure.max_retries} on "
        reason += f"{failure.base_model} after {failure.failure_kind}"
    elif choice == "smaller_model":
        # The smaller model's own pinned weights, not the failed model's revision.
        smaller = config.model_dump(mode="json") | {
            "base_model": failure.smaller_model,
            "base_revision": MODEL_REVISIONS[failure.smaller_model],
        }
        outputs[CONFIG_KEY] = RunConfig.model_validate(smaller).model_dump(mode="json")
        reason = (
            f"switched from {failure.base_model} to {failure.smaller_model} after "
            f"{failure.failure_kind}; preflight must pass again"
        )
    else:
        reason = _stop_reason(failure)
    return Step(_NEXT_STATE[choice], reason, Usage(), outputs)


def _choose_with_model(
    run: RunContext,
    failure: TrainingFailure,
    choose: Chooser,
    agent: Callable[[], AgentModel],
    instance: str,
) -> tuple[Option, dict[str, Any], list[AgentCall]]:
    """Ask the agent's model; fall back to the rule chooser on any trouble.

    Returns:
        The choice, what to save about who chose (chosen_by, chooser_detail), and
        the model calls made, which are also saved in agent_calls.
    """
    calls: list[AgentCall] = []

    def save(
        call: AgentCall,
    ) -> None:
        calls.append(call)
        if run.record_agent_call is not None:
            run.record_agent_call(call)

    try:
        model = RecordedAgentModel(
            agent(),
            save=save,
            run_id=run.run_id,
            state=State.TRAINING_FAILED,
            agent=ORCHESTRATOR_AGENT,
            instance=instance,
        )
        picked, detail = _ask_model(model, failure)
    except Exception as exc:  # The model could not even be built (a bad .env).
        picked, detail = None, f"model unavailable {type(exc).__name__}: {str(exc)[:200]}"
    if picked is not None:
        return picked, {"chosen_by": "model", "chooser_detail": detail}, calls
    logger.warning(f"run {run.run_id}: {detail}; the rule chooses")
    return choose(failure), {"chosen_by": "rule_fallback", "chooser_detail": detail}, calls


def training_failed_handler(
    max_retries: int = MAX_TRAINING_RETRIES,
    choose: Chooser = rule_choice,
    agent: Callable[[], AgentModel] | None = None,
    agent_instance: str = "agents",
    agent_gpu_usd_per_hour: float | None = None,
) -> Handler:
    """Build the TRAINING_FAILED handler.

    Args:
        max_retries: Most retries allowed per model. 0 means never retry.
        choose: Picks one of the open options. Defaults to rule_choice. With an
            agent it is the fallback when the model gives no usable answer.
        agent: Builds the agents' model, or None to use choose alone. A model
            that cannot be built, errors, or answers anything but one option name
            is replaced by choose for that decision.
        agent_instance: The machine that serves the model, as logged with each call.
        agent_gpu_usd_per_hour: What that machine costs, to price the calls. None
            makes the handler's spend unknown when the model was called.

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
        who: dict[str, Any] = {}
        usage: Usage | None = Usage()
        if agent is None:
            choice = choose(failure)
        else:
            choice, who, calls = _choose_with_model(run, failure, choose, agent, agent_instance)
            usage = calls_usage(calls, agent_gpu_usd_per_hour)
        if choice not in failure.open_options:
            chosen = repr(choice)[:200]
            reason = f"orchestrator chose {chosen}, not one of {list(failure.open_options)}"
            logger.warning(f"run {run.run_id}: {reason}")
            outputs = {"decision": "refused", "chosen": chosen, **_facts(failure), **who}
            return Step(State.FAILED, reason, usage, outputs)
        logger.info(f"run {run.run_id}: TRAINING_FAILED chose {choice}")
        step = _step_for(run.config, failure, choice)
        return replace(step, usage=usage, outputs={**step.outputs, **who})

    return handler


def server_error_limit_step(
    exc: ServerErrorLimitReached,
) -> Step:
    """The move to FAILED for a case the model server kept failing at AUDIT_RUN.

    Sandbox's own message says to resume with a higher ceiling. A run that
    ends in FAILED is never resumed, and a new run compares into a new folder
    that starts its count at zero, so this reason says to start a new run
    instead. The config's eval.max_server_errors_per_case is for a server
    that fails now and then, not one that is down.

    Args:
        exc: What compare raised.

    Returns:
        A move to FAILED. Its outputs say which case and arm, how many server
        errors, the ceiling, and the last error, so the record shows them.
    """
    reason = (
        f"the model server failed {exc.attempts} times on case {exc.case_id} in the "
        f"{exc.arm} arm, more than max_server_errors_per_case={exc.ceiling}; the last was "
        f"{exc.last_error}. The server failed, not the model, so no episode or score was "
        "recorded for the case. Fix the server, then start a new run"
    )
    outputs = {
        "failure_kind": "server_error_limit",
        "arm": exc.arm,
        "case_id": exc.case_id,
        "server_errors": exc.attempts,
        "max_server_errors_per_case": exc.ceiling,
        "last_error": exc.last_error,
    }
    logger.error(f"run {exc.run_id}: {reason}")
    return Step(State.FAILED, reason, None, outputs)


def retry_server_errors(
    attempt: Callable[[], T],
    max_attempts: int,
    wait_s: float,
    sleep: Callable[[float], None] = time.sleep,
    retryable: tuple[type[Exception], ...] = (ModelServerError,),
) -> tuple[T, int]:
    """Call attempt, and call it again after each retryable error.

    attempt must resume what an earlier call saved, as compare(resume=True)
    does, so a case finished before the error is not run twice. Anything else
    it raises, ServerErrorLimitReached included, goes straight to the caller.

    Args:
        attempt: Runs the work once and returns its result.
        max_attempts: Most calls of attempt, at least 1.
        wait_s: Seconds to wait before the second call, doubled before each
            later one, and never more than MAX_RETRY_WAIT_S. 0 or more.
        sleep: Waits that many seconds. Tests pass one that does not wait.
        retryable: The errors that mean the server, not the work, failed.

    Returns:
        What the first call that does not raise returns, and how many calls it took.

    Raises:
        ValueError: If max_attempts or wait_s is out of range.
        Exception: The last retryable error, if every call raised one.
    """
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError(f"max_attempts must be a whole number of at least 1, got {max_attempts!r}")
    if type(wait_s) not in (int, float) or not math.isfinite(wait_s) or wait_s < 0:
        raise ValueError(f"wait_s must be a number of at least 0, got {wait_s!r}")
    for number in range(1, max_attempts + 1):
        try:
            return attempt(), number
        except retryable as exc:
            if number == max_attempts:
                raise
            wait = min(wait_s * 2 ** (number - 1), MAX_RETRY_WAIT_S)
            logger.warning(
                f"server error on attempt {number} of {max_attempts}; trying again in {wait}s: "
                f"{type(exc).__name__}: {exc}"
            )
            sleep(wait)
    raise AssertionError("unreachable: the last attempt returns or raises")


def server_unavailable_step(
    exc: Exception,
    attempts: int,
) -> Step:
    """The move to FAILED when every attempt of the comparison hit a server error.

    Args:
        exc: The last error: a ModelServerError, or a serving check that could
            not read the server.
        attempts: How many times the comparison was called.

    Returns:
        A move to FAILED, with the attempts and the last error in its outputs.
    """
    reason = (
        f"the model server failed on each of {attempts} attempts of the comparison; the last "
        f"error was {type(exc).__name__}: {exc}. The server failed, not the model, so no "
        "episode was recorded for the case it was on. Fix the server, then start a new run"
    )
    outputs = {
        "failure_kind": "server_unavailable",
        "attempts": attempts,
        "last_error": f"{type(exc).__name__}: {exc}",
    }
    logger.error(reason)
    return Step(State.FAILED, reason, None, outputs)
