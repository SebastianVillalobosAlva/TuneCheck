"""Log every call an agent makes to its model (decision 0009, hard rule 8).

The agents (the auditor, the eval builder and the orchestrator's chooser now; the
data and training agents later) run on one self-hosted model. Platform wraps
whichever model object a section's agent uses in RecordedAgentModel, which times
each call and saves an AgentCall row: the model as configured, the instance that
served it, the seconds, and the tokens the server reported. A call that raises is
saved with its error before the error goes on, so a failed audit still shows what
it spent.

calls_usage turns a state's calls into the handler's Usage. Self-hosted calls
cost GPU time, not API charges: gpu_usd is the calls' seconds times the agents
instance's hourly rate, a lower bound because loading and idle time are not
counted. When the rate or any call's tokens are unknown, the spend is unknown
(None), never 0. AgentCallLog does the saving and the pricing for one handler, and
its spend is also unknown when a call was made but could not be saved.

Any section's agent model works, as long as it has a name and a respond(messages,
tools) method whose turn carries input_tokens and output_tokens.
"""

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from tunecheck.platform.database import AgentCall, Usage
from tunecheck.platform.states import State

logger = logging.getLogger(__name__)

_ERROR_CHARS = 500


class AgentModel(Protocol):
    """What every section's agent model looks like from the outside."""

    name: str

    def respond(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> Any:
        """Return the model's next turn, with input_tokens and output_tokens."""
        ...


def _count(
    value: Any,
) -> int | None:
    """A token count the server reported, or None. Never a made-up 0."""
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**63:
        return value
    return None


def _error_text(
    exc: BaseException,
) -> str:
    """The error as one short line for the log row."""
    return f"{type(exc).__name__}: {exc}"[:_ERROR_CHARS]


class RecordedAgentModel:
    """An agent model that saves one AgentCall per respond() call.

    It passes every turn and every error through unchanged, so the agent's own
    loop and its caps behave exactly as without it.

    Args:
        model: The section's agent model.
        save: Saves one call, usually RunDatabase.record_agent_call.
        run_id: The run the agent works for.
        state: The state the agent runs in.
        agent: Which agent, such as "auditor".
        instance: The machine that serves the model, such as "agents-vm".
        clock: Seconds on a monotonic clock. Tests pass a fake one.
    """

    def __init__(
        self,
        model: AgentModel,
        *,
        save: Callable[[AgentCall], None],
        run_id: str,
        state: State,
        agent: str,
        instance: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model = model
        self._save = save
        self._clock = clock
        self._fields = {"run_id": run_id, "state": state, "agent": agent, "instance": instance}
        self.name: str = model.name

    def _record(
        self,
        seconds: float,
        input_tokens: int | None,
        output_tokens: int | None,
        error: str | None,
    ) -> None:
        call = AgentCall(
            model=self.name,
            seconds=seconds,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            error=error,
            **self._fields,
        )
        self._save(call)

    def respond(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> Any:
        """Ask the model for its next turn, and save the call.

        Raises:
            Whatever the model raises, after the failed call is saved.
        """
        start = self._clock()
        try:
            turn = self._model.respond(messages, tools)
        except Exception as exc:
            self._record(self._clock() - start, None, None, _error_text(exc))
            raise
        seconds = self._clock() - start
        input_tokens = _count(getattr(turn, "input_tokens", None))
        output_tokens = _count(getattr(turn, "output_tokens", None))
        self._record(seconds, input_tokens, output_tokens, None)
        return turn


def calls_usage(
    calls: Sequence[AgentCall],
    gpu_usd_per_hour: float | None,
) -> Usage | None:
    """What a handler's agent calls spent, or None when any part is unknown.

    Args:
        calls: The calls the handler made.
        gpu_usd_per_hour: The agents instance's hourly rate, or None if unknown.

    Returns:
        Usage() for no calls (nothing spent). None if the rate is unknown or any
        call has no token counts, failed calls included. Otherwise the tokens and
        gpu_usd, with hosted_api_usd 0: the agents' model is self-hosted.
    """
    if not calls:
        return Usage()
    unknown = any(call.input_tokens is None or call.output_tokens is None for call in calls)
    if gpu_usd_per_hour is None or unknown:
        return None
    return Usage(
        gpu_usd=sum(call.seconds for call in calls) / 3600 * gpu_usd_per_hour,
        input_tokens=sum(call.input_tokens or 0 for call in calls),
        output_tokens=sum(call.output_tokens or 0 for call in calls),
    )


class AgentCallLog:
    """The calls one handler's agent makes, saved and priced together.

    An agent's own loop may catch what its model raises, so a call that could not be
    saved is remembered here too. The call was made, so the spend is then unknown.

    Args:
        save: Saves one call, usually RunContext.record_agent_call.
        run_id: The run the agent works for.
        state: The state the agent runs in.
        agent: Which agent, such as "auditor".
        instance: The machine that serves the model.
        gpu_usd_per_hour: That machine's hourly rate, or None if unknown.

    Raises:
        ValueError: If save is None: an agent's calls must never go unlogged.
    """

    def __init__(
        self,
        save: Callable[[AgentCall], None] | None,
        *,
        run_id: str,
        state: State,
        agent: str,
        instance: str,
        gpu_usd_per_hour: float | None,
    ) -> None:
        if save is None:
            raise ValueError(f"the {agent} agent needs RunContext.record_agent_call")
        self._save = save
        self._fields = {"run_id": run_id, "state": state, "agent": agent, "instance": instance}
        self._gpu_usd_per_hour = gpu_usd_per_hour
        self._calls: list[AgentCall] = []
        self._save_error: Exception | None = None

    def __len__(self) -> int:
        """How many calls were saved."""
        return len(self._calls)

    def _keep(
        self,
        call: AgentCall,
    ) -> None:
        try:
            self._save(call)
        except Exception as exc:
            self._save_error = exc
            raise
        self._calls.append(call)

    def wrap(
        self,
        model: AgentModel,
    ) -> RecordedAgentModel:
        """The model, with every call it answers saved in this log."""
        return RecordedAgentModel(model, save=self._keep, **self._fields)

    def check_saved(self) -> None:
        """Raise the error that kept a call from being saved, if there was one."""
        if self._save_error is not None:
            raise self._save_error

    def usage(self) -> Usage | None:
        """What the calls spent (calls_usage), or None if one could not be saved."""
        if self._save_error is not None:
            return None
        return calls_usage(self._calls, self._gpu_usd_per_hour)
