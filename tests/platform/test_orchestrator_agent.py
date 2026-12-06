"""The agents' model chooses at TRAINING_FAILED, inside the guard.

Each rule both ways: a usable answer is followed, and an error, a reply that is not
exactly one option, or a model that cannot be built falls back to the rule. Whatever
the model says, the run never goes past the retry limit or takes a closed option.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.platform.test_orchestrator import (
    REQUEST,
    TRAINED,
    _at_training_failed,
    _handlers,
    _with_model,
)
from tunecheck.platform.database import RunDatabase
from tunecheck.platform.graph import run_request
from tunecheck.platform.handlers import RunContext, Step
from tunecheck.platform.orchestrator import (
    ERROR,
    NOT_RETRYABLE,
    OUT_OF_MEMORY,
    describe_failure,
    failure_prompt,
    parse_choice,
    rule_choice,
    training_failed_handler,
)
from tunecheck.platform.states import State

_USED_UP = {"base_model": "Qwen/Qwen3-8B", "retries_used": 2}
MODEL_NAME = "google/gemma-4-e4b-it@4ecc2ba63bca, bf16"


@dataclass(frozen=True)
class _Turn:
    text: str = ""
    input_tokens: Any = 120
    output_tokens: Any = 3
    problem: str | None = None


class _Model:
    """A model that answers with the given replies in turn; an exception is raised."""

    name = MODEL_NAME

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.seen: list[Any] = []

    def respond(self, messages: Any, tools: Any) -> Any:
        self.seen.append((messages, tools))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply if isinstance(reply, _Turn) else _Turn(reply)


def _handler(model: _Model, max_retries: int = 2, rate: float | None = 2.0) -> Any:
    return training_failed_handler(
        max_retries, agent=lambda: model, agent_instance="agents-vm", agent_gpu_usd_per_hour=rate
    )


# Reading the answer


@pytest.mark.parametrize(
    ("text", "option"),
    [
        ("retry", "retry"),
        ("  Retry.\n", "retry"),
        ("`smaller_model`", "smaller_model"),
        ('"stop"', "stop"),
    ],
)
def test_a_reply_that_is_exactly_one_option_is_read(text: str, option: str) -> None:
    assert parse_choice(text) == option


@pytest.mark.parametrize(
    "text",
    [
        "",
        "retry or stop",
        "I would retry",
        "retry, because it may be a transient error",
        "smaller model",
        "start",
        None,
        3,
        ["retry"],
    ],
)
def test_anything_else_is_not_an_answer(text: Any) -> None:
    assert parse_choice(text) is None


# Following and falling back


def test_a_usable_answer_is_followed_and_the_choice_is_saved_as_the_models() -> None:
    model = _Model("stop")
    step = _handler(model)(_at_training_failed())  # The rule would retry here.
    assert step.next_state is State.FAILED
    assert step.outputs["decision"] == "stop"
    assert step.outputs["chosen_by"] == "model"
    assert step.outputs["chooser_detail"] == "model chose"
    assert "chose to stop rather than retry" in step.reason
    assert len(model.seen) == 1


def test_the_model_can_pick_retry_where_the_rule_would_switch_model() -> None:
    # After out of memory retry is closed, so the model's retry is refused (below);
    # smaller_model is the model's own pick here.
    step = _handler(_Model("smaller_model"))(_at_training_failed(failure_kind=ERROR))
    assert step.next_state is State.PREFLIGHT
    assert step.outputs["chosen_by"] == "model"
    assert step.outputs["failure_kind"] == ERROR


@pytest.mark.parametrize(
    "reply",
    [
        RuntimeError("boom"),
        "I think it should retry",
        "retry or stop",
        "",
        _Turn("retry", problem="the reply cannot be used"),
    ],
)
def test_no_usable_answer_falls_back_to_the_rule(reply: Any) -> None:
    run = _at_training_failed()
    step = _handler(_Model(reply))(run)
    expected = rule_choice(describe_failure(run, 2))
    assert step.outputs["decision"] == expected == "retry"
    assert step.outputs["chosen_by"] == "rule_fallback"
    assert step.outputs["chooser_detail"]
    assert step.next_state is State.TRAINING


def test_a_model_that_cannot_be_built_falls_back_to_the_rule() -> None:
    def broken() -> Any:
        raise ValueError("TUNECHECK_AGENT_BASE_URL is not set")

    step = training_failed_handler(2, agent=broken)(_at_training_failed())
    assert step.outputs["chosen_by"] == "rule_fallback"
    assert "TUNECHECK_AGENT_BASE_URL" in step.outputs["chooser_detail"]
    assert step.next_state is State.TRAINING


def test_without_an_agent_nothing_about_a_model_is_saved() -> None:
    step = training_failed_handler(2)(_at_training_failed())
    assert "chosen_by" not in step.outputs
    assert step.usage is not None


# The guard still decides what is allowed


def test_a_closed_option_the_model_names_still_ends_the_run_in_failed() -> None:
    run = _at_training_failed(failure_kind=OUT_OF_MEMORY)  # retry is closed
    step = _handler(_Model("retry"))(run)
    assert step.next_state is State.FAILED
    assert step.outputs["decision"] == "refused"
    assert step.outputs["chosen_by"] == "model"
    assert "not one of" in step.reason


def test_the_retry_limit_holds_whatever_the_model_says() -> None:
    last = {"decision": "retry", "base_model": "Qwen/Qwen3-8B", "retries_used": 2}
    step = _handler(_Model("retry"))(_at_training_failed(last_decision=last))
    assert step.next_state is State.FAILED
    assert step.outputs["decision"] == "refused"


@pytest.mark.parametrize("reply", ["retry", "smaller_model", "stop", "garbage"])
@pytest.mark.parametrize(
    "scenario",
    [
        {"failure_kind": None},
        {"failure_kind": OUT_OF_MEMORY},
        {"failure_kind": NOT_RETRYABLE},
        {"failure_kind": "something new"},
        {"failure_kind": ERROR, "config": _with_model("Qwen/Qwen3-4B")},
        {
            "failure_kind": ERROR,
            "last_decision": {"base_model": "Qwen/Qwen3-8B", "retries_used": 2},
        },
    ],
)
def test_across_scripted_failures_no_answer_leaves_the_open_options(
    reply: str,
    scenario: dict[str, Any],
) -> None:
    """The small eval: every scripted failure, every answer a model could give."""
    run = _at_training_failed(**scenario)
    failure = describe_failure(run, 2)
    step = _handler(_Model(reply))(run)
    if reply == "garbage":
        assert step.outputs["decision"] == rule_choice(failure)
    elif reply in failure.open_options:
        assert step.outputs["decision"] == reply
    else:
        assert step.outputs["decision"] == "refused" and step.next_state is State.FAILED
    if step.outputs["decision"] == "retry":
        assert step.outputs["retries_used"] <= 2


def test_a_smaller_model_is_still_refused_for_an_adapter_that_is_not_trained_here() -> None:
    config = TRAINED.model_copy(
        update={
            "candidate": TRAINED.candidate.model_copy(
                update={"source": "existing_adapter", "adapter": f"o/r@{'a' * 40}"}
            )
        }
    )
    run = _at_training_failed(config, failure_kind=OUT_OF_MEMORY)
    step = _handler(_Model("smaller_model"))(run)
    assert step.next_state is State.FAILED and step.outputs["decision"] == "refused"


# What the model is shown


def test_the_prompt_lists_only_open_options_and_why_the_others_are_closed() -> None:
    failure = describe_failure(_at_training_failed(failure_kind=OUT_OF_MEMORY), 2)
    system, user = failure_prompt(failure)
    assert system["role"] == "system" and user["role"] == "user"
    assert "- smaller_model:" in user["content"] and "- stop:" in user["content"]
    assert "- retry:" not in user["content"]
    assert "Closed: retry (the same model would run out of memory again)" in user["content"]
    assert "Qwen/Qwen3-4B" in user["content"]


def test_the_model_is_sent_no_tools() -> None:
    model = _Model("stop")
    _handler(model)(_at_training_failed())
    assert model.seen[0][1] == []


# The record


def test_the_call_is_saved_with_its_model_instance_and_tokens(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    run_id = db.create_run(REQUEST)
    base = _at_training_failed()
    run = RunContext(run_id, REQUEST, base.outputs, base.config, None, db.record_agent_call)
    step = _handler(_Model("retry"))(run)
    [call] = db.agent_calls(run_id)
    assert (call.agent, call.state, call.instance) == (
        "orchestrator",
        State.TRAINING_FAILED,
        "agents-vm",
    )
    assert call.model == MODEL_NAME
    assert (call.input_tokens, call.output_tokens, call.error) == (120, 3, None)
    assert step.usage is not None and step.usage.input_tokens == 120
    assert step.usage.gpu_usd > 0 and step.usage.hosted_api_usd == 0


def test_a_failed_call_is_saved_with_its_error_and_the_spend_is_unknown(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    run_id = db.create_run(REQUEST)
    base = _at_training_failed()
    run = RunContext(run_id, REQUEST, base.outputs, base.config, None, db.record_agent_call)
    step = _handler(_Model(RuntimeError("503")))(run)
    [call] = db.agent_calls(run_id)
    assert call.error == "RuntimeError: 503" and call.input_tokens is None
    assert step.usage is None  # Unknown, not 0.


def test_with_no_hourly_rate_the_spend_is_unknown() -> None:
    step = _handler(_Model("retry"), rate=None)(_at_training_failed())
    assert step.usage is None


def test_through_a_whole_run_the_model_drives_the_retries_and_the_limit_still_holds(
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    attempts: list[int] = []

    def failing(run: RunContext) -> Step:
        attempts.append(1)
        return Step(State.TRAINING_FAILED, "boom")

    handlers = _handlers(failing, max_retries=2)
    handlers[State.TRAINING_FAILED] = _handler(_Model("retry"), max_retries=2)
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert len(attempts) == 3  # First try and two retries; the third "retry" is refused.
    assert len(db.agent_calls(end.run_id)) == 3
    assert end.outputs["decision"] == "refused" and end.outputs["chosen_by"] == "model"
