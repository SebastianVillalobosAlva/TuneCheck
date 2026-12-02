"""The orchestrator's failure handling at TRAINING_FAILED.

Each rule is tested both ways: the option it opens is taken when it should be,
and refused when it should not. The end-to-end tests run whole requests whose
training fails, so the retry limit and the model switch are checked against the
saved record, not only against the handler's answer.
"""

from pathlib import Path
from typing import Any

import pytest

from tunecheck import main as cli
from tunecheck.contracts import CandidateConfig, RunConfig
from tunecheck.platform.database import MODEL_REVISIONS, RunDatabase, Usage
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.graph import run_request
from tunecheck.platform.handlers import CONFIG_KEY, RunContext, Step, stub_handlers
from tunecheck.platform.integration import FAKE_COMMIT, FAKE_CONFIG, fake_run_handlers
from tunecheck.platform.orchestrator import (
    ERROR,
    NOT_RETRYABLE,
    OUT_OF_MEMORY,
    TrainingFailure,
    describe_failure,
    rule_choice,
    training_failed_handler,
)
from tunecheck.platform.states import State

REQUEST = "fine-tune Qwen3-8B on support tickets for customer_support_v1"
# The request side checks the named model against the config (request_reader).
REQUEST_14B = "fine-tune Qwen3-14B on support tickets for customer_support_v1"

TRAINED = RunConfig(
    base_model="Qwen/Qwen3-8B",
    base_revision=FAKE_COMMIT,
    thinking_mode=False,
    workflow="customer_support_v1",
    candidate=CandidateConfig(
        source="train", dataset=f"tunecheck/support_tickets@{FAKE_COMMIT}", recipe="qlora_v1"
    ),
    precision="bf16",
)


def _with_model(model: str) -> RunConfig:
    return TRAINED.model_copy(update={"base_model": model})


def _at_training_failed(
    config: RunConfig | None = TRAINED,
    failure_kind: Any = None,
    last_decision: dict[str, Any] | None = None,
) -> RunContext:
    """A run that has just reached TRAINING_FAILED."""
    outputs: dict[State, dict[str, Any]] = {}
    if failure_kind is not None:
        outputs[State.TRAINING] = {"failure_kind": failure_kind}
    if last_decision is not None:
        outputs[State.TRAINING_FAILED] = last_decision
    return RunContext("run-1", REQUEST, outputs, config)


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


def _handlers(
    training: Any,
    max_retries: int = 2,
    config: RunConfig = TRAINED,
) -> dict[State, Any]:
    """Stubs, a REQUEST that sets config, the given TRAINING, and the orchestrator."""
    handlers = stub_handlers()
    handlers[State.REQUEST] = lambda run: Step(
        State.CONFIGURED, "ok", outputs={CONFIG_KEY: config.model_dump(mode="json")}
    )
    handlers[State.TRAINING] = training
    handlers[State.TRAINING_FAILED] = training_failed_handler(max_retries)
    return handlers


def _decisions(db: RunDatabase, run_id: str) -> list[str]:
    return [
        row.outputs["decision"]
        for row in db.transitions(run_id)
        if row.from_state is State.TRAINING_FAILED
    ]


# Retry


def test_an_error_with_retries_left_is_retried() -> None:
    step = training_failed_handler(2)(_at_training_failed())
    assert step.next_state is State.TRAINING
    assert step.reason == f"retry 1 of 2 on Qwen/Qwen3-8B after {ERROR}"
    assert step.outputs == {
        "decision": "retry",
        "base_model": "Qwen/Qwen3-8B",
        "failure_kind": ERROR,
        "retries_used": 1,
    }


def test_retries_count_up_from_the_last_decision() -> None:
    last = {"decision": "retry", "base_model": "Qwen/Qwen3-8B", "retries_used": 1}
    step = training_failed_handler(2)(_at_training_failed(last_decision=last))
    assert step.next_state is State.TRAINING
    assert step.outputs["retries_used"] == 2


def test_an_error_with_no_retries_left_stops() -> None:
    last = {"decision": "retry", "base_model": "Qwen/Qwen3-8B", "retries_used": 2}
    step = training_failed_handler(2)(_at_training_failed(last_decision=last))
    assert step.next_state is State.FAILED
    assert step.reason == (
        f"stopped after {ERROR} on Qwen/Qwen3-8B: retries used up (2 of 2); "
        "chose to stop rather than smaller_model"
    )
    assert step.outputs["decision"] == "stop"


def test_a_missing_saved_retry_count_on_the_same_model_is_an_error_not_a_reset() -> None:
    last = {"decision": "retry", "base_model": "Qwen/Qwen3-8B"}
    with pytest.raises(ValueError, match="retries_used=None"):
        training_failed_handler(2)(_at_training_failed(last_decision=last))


def test_zero_retries_stops_at_the_first_error() -> None:
    step = training_failed_handler(0)(_at_training_failed())
    assert step.next_state is State.FAILED
    assert "retries used up (0 of 0)" in step.reason


def test_a_new_model_starts_its_retry_count_again() -> None:
    last = {"decision": "smaller_model", "base_model": "Qwen/Qwen3-8B", "retries_used": 2}
    run = _at_training_failed(_with_model("Qwen/Qwen3-4B"), last_decision=last)
    step = training_failed_handler(2)(run)
    assert step.next_state is State.TRAINING
    assert step.outputs["retries_used"] == 1


def test_a_corrupt_saved_retry_count_is_an_error_not_a_reset() -> None:
    last = {"decision": "retry", "base_model": "Qwen/Qwen3-8B", "retries_used": "2"}
    with pytest.raises(ValueError, match="retries_used"):
        training_failed_handler(2)(_at_training_failed(last_decision=last))


# Smaller model


def test_out_of_memory_switches_to_the_next_smaller_model() -> None:
    step = training_failed_handler(2)(_at_training_failed(failure_kind=OUT_OF_MEMORY))
    assert step.next_state is State.PREFLIGHT
    assert "switched from Qwen/Qwen3-8B to Qwen/Qwen3-4B" in step.reason
    assert "preflight must pass again" in step.reason
    new = RunConfig.model_validate(step.outputs[CONFIG_KEY])
    pinned = MODEL_REVISIONS["Qwen/Qwen3-4B"]
    assert new == _with_model("Qwen/Qwen3-4B").model_copy(update={"base_revision": pinned})
    assert step.outputs["base_model"] == "Qwen/Qwen3-8B"  # The model that failed.


def test_out_of_memory_on_14b_goes_to_8b() -> None:
    run = _at_training_failed(_with_model("Qwen/Qwen3-14B"), failure_kind=OUT_OF_MEMORY)
    step = training_failed_handler(2)(run)
    new = RunConfig.model_validate(step.outputs[CONFIG_KEY])
    assert new.base_model == "Qwen/Qwen3-8B"
    assert new.base_revision == MODEL_REVISIONS["Qwen/Qwen3-8B"]


def test_out_of_memory_on_the_smallest_model_stops() -> None:
    run = _at_training_failed(_with_model("Qwen/Qwen3-4B"), failure_kind=OUT_OF_MEMORY)
    step = training_failed_handler(2)(run)
    assert step.next_state is State.FAILED
    assert step.reason.endswith("no smaller supported model to try")


def test_out_of_memory_is_not_retried_on_the_same_model() -> None:
    run = _at_training_failed(_with_model("Qwen/Qwen3-4B"), failure_kind=OUT_OF_MEMORY)
    failure = describe_failure(run, 2)
    assert "retry" not in failure.open_options
    assert failure.closed["retry"] == "the same model would run out of memory again"
    step = training_failed_handler(2, choose=lambda failure: "retry")(run)
    assert step.next_state is State.FAILED  # Not even a chooser can retry it.
    assert "not one of ['stop']" in step.reason


def test_an_existing_adapter_stop_says_why_it_cannot_switch() -> None:
    step = training_failed_handler(2)(_at_training_failed(FAKE_CONFIG, failure_kind=OUT_OF_MEMORY))
    assert step.reason == (
        "stopped after out_of_memory on Qwen/Qwen3-8B: the same model would run out of "
        "memory again; an existing adapter belongs to its base model"
    )


def test_an_existing_adapter_never_switches_model() -> None:
    run = _at_training_failed(FAKE_CONFIG, failure_kind=OUT_OF_MEMORY)
    failure = describe_failure(run, 2)
    assert failure.smaller_model is None
    assert "smaller_model" not in failure.open_options


@pytest.mark.parametrize("kind", ["timeout", "", 7, ["out_of_memory"], {"x": 1}, "OOM"])
def test_an_unknown_failure_kind_counts_as_a_plain_error_and_is_logged(
    kind: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    run = _at_training_failed(failure_kind=kind)
    assert describe_failure(run, 2).failure_kind == ERROR
    assert "unknown failure_kind" in caplog.text
    step = training_failed_handler(2)(run)
    assert step.outputs["reported_failure_kind"] == repr(kind)


def test_a_known_failure_kind_is_not_logged_or_saved_twice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    step = training_failed_handler(2)(_at_training_failed(failure_kind=ERROR))
    assert "unknown failure_kind" not in caplog.text
    assert "reported_failure_kind" not in step.outputs


# The chooser is held to the open options


@pytest.mark.parametrize("choice", ["launch", None, 3, "RETRY"])
def test_a_choice_that_is_not_an_option_fails_the_run(choice: Any) -> None:
    step = training_failed_handler(2, choose=lambda failure: choice)(_at_training_failed())
    assert step.next_state is State.FAILED
    assert step.reason.startswith(f"orchestrator chose {choice!r}, not one of")
    assert step.outputs == {
        "decision": "refused",
        "chosen": repr(choice),
        "base_model": "Qwen/Qwen3-8B",
        "failure_kind": ERROR,
        "retries_used": 0,
    }


def test_a_long_refused_choice_is_cut_in_the_record() -> None:
    step = training_failed_handler(2, choose=lambda failure: "x" * 5000)(_at_training_failed())
    assert len(step.outputs["chosen"]) == 200


def test_a_chooser_cannot_retry_past_the_limit() -> None:
    last = {"decision": "retry", "base_model": "Qwen/Qwen3-8B", "retries_used": 2}
    handler = training_failed_handler(2, choose=lambda failure: "retry")
    step = handler(_at_training_failed(last_decision=last))
    assert step.next_state is State.FAILED
    assert "not one of ['smaller_model', 'stop']" in step.reason


def test_a_chooser_cannot_switch_an_existing_adapter() -> None:
    handler = training_failed_handler(2, choose=lambda failure: "smaller_model")
    step = handler(_at_training_failed(FAKE_CONFIG))
    assert step.next_state is State.FAILED


def test_a_chooser_may_stop_while_retries_are_left() -> None:
    step = training_failed_handler(2, choose=lambda failure: "stop")(_at_training_failed())
    assert step.next_state is State.FAILED
    assert step.reason.endswith("chose to stop rather than retry, smaller_model")


def test_the_chooser_is_told_the_facts() -> None:
    seen: list[TrainingFailure] = []

    def choose(failure: TrainingFailure) -> str:
        seen.append(failure)
        return "stop"

    training_failed_handler(1, choose=choose)(_at_training_failed(failure_kind=OUT_OF_MEMORY))
    assert seen == [
        TrainingFailure(
            base_model="Qwen/Qwen3-8B",
            failure_kind=OUT_OF_MEMORY,
            retries_used=0,
            max_retries=1,
            smaller_model="Qwen/Qwen3-4B",
            open_options=("smaller_model", "stop"),
            closed={"retry": "the same model would run out of memory again"},
            reported_kind=OUT_OF_MEMORY,
        )
    ]


def test_rule_choice_only_picks_open_options() -> None:
    for kind in (ERROR, OUT_OF_MEMORY):
        for options in [("stop",), ("retry", "stop"), ("smaller_model", "stop")]:
            failure = TrainingFailure("Qwen/Qwen3-8B", kind, 0, 2, "Qwen/Qwen3-4B", options)
            assert rule_choice(failure) in options


# Bad input


def test_no_config_fails_the_run() -> None:
    step = training_failed_handler(2)(_at_training_failed(config=None))
    assert step.next_state is State.FAILED
    assert step.reason == "TRAINING_FAILED reached with no run config"


@pytest.mark.parametrize("bad", [-1, True, 1.5, "2", None])
def test_max_retries_must_be_an_int_of_zero_or_more(bad: Any) -> None:
    with pytest.raises(ValueError, match="max_retries"):
        training_failed_handler(bad)


# Whole runs


def test_a_job_that_fails_twice_then_works_reaches_done(db: RunDatabase) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(1)
        if len(attempts) <= 2:
            return Step(State.TRAINING_FAILED, "job crashed")
        return Step(State.AUDIT_RUN, "adapter ready")

    end = run_with_fake_approvals(REQUEST, db, _handlers(training, max_retries=2))
    assert end.to_state is State.DONE
    assert len(attempts) == 3
    assert _decisions(db, end.run_id) == ["retry", "retry"]


def test_a_job_that_always_fails_stops_after_the_limit(db: RunDatabase) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(1)
        return Step(State.TRAINING_FAILED, "job crashed")

    end = run_request(REQUEST, db, _handlers(training, max_retries=3))
    assert end.to_state is State.FAILED
    assert "retries used up (3 of 3)" in end.reason
    assert len(attempts) == 4  # The first try and three retries, never more.
    assert _decisions(db, end.run_id) == ["retry", "retry", "retry", "stop"]


def test_out_of_memory_on_8b_trains_4b_after_a_second_preflight(db: RunDatabase) -> None:
    preflighted, trained = [], []

    def preflight(run: RunContext) -> Step:
        preflighted.append(run.config.base_model)
        return Step(State.DATA, "fits")

    def training(run: RunContext) -> Step:
        trained.append(run.config.base_model)
        if run.config.base_model == "Qwen/Qwen3-8B":
            return Step(
                State.TRAINING_FAILED, "CUDA out of memory", outputs={"failure_kind": OUT_OF_MEMORY}
            )
        return Step(State.AUDIT_RUN, "adapter ready")

    handlers = _handlers(training)
    handlers[State.PREFLIGHT] = preflight
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE
    assert preflighted == ["Qwen/Qwen3-8B", "Qwen/Qwen3-4B"]
    assert trained == ["Qwen/Qwen3-8B", "Qwen/Qwen3-4B"]
    assert _decisions(db, end.run_id) == ["smaller_model"]


def test_out_of_memory_on_every_model_stops_at_the_smallest(db: RunDatabase) -> None:
    trained = []

    def training(run: RunContext) -> Step:
        trained.append(run.config.base_model)
        return Step(
            State.TRAINING_FAILED, "CUDA out of memory", outputs={"failure_kind": OUT_OF_MEMORY}
        )

    config = _with_model("Qwen/Qwen3-14B")
    end = run_request(REQUEST_14B, db, _handlers(training, config=config))
    assert end.to_state is State.FAILED
    assert trained == ["Qwen/Qwen3-14B", "Qwen/Qwen3-8B", "Qwen/Qwen3-4B"]
    assert end.reason.endswith("no smaller supported model to try")


def test_a_chooser_that_raises_fails_the_run_with_the_reason(db: RunDatabase) -> None:
    def choose(failure: TrainingFailure) -> str:
        raise RuntimeError("model unavailable")

    handlers = _handlers(lambda run: Step(State.TRAINING_FAILED, "job crashed"))
    handlers[State.TRAINING_FAILED] = training_failed_handler(2, choose=choose)
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert "RuntimeError: model unavailable" in end.reason


# The command line


def test_the_cli_passes_the_retry_limit_to_the_fake_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    def fake_run_handlers(path: Path, max_training_retries: int) -> dict[State, Any]:
        seen.append(max_training_retries)
        return stub_handlers()

    argv = ["tunecheck", "--task", REQUEST, "--db", str(tmp_path / "runs.db"), "--fake-run"]
    monkeypatch.setattr("sys.argv", [*argv, "--max-training-retries", "5"])
    monkeypatch.setattr(cli, "fake_run_handlers", fake_run_handlers)
    cli.main()
    assert seen == [5]


@pytest.mark.parametrize("extra", [[], ["--fake-run"]])
def test_the_cli_refuses_a_negative_retry_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
) -> None:
    argv = ["tunecheck", "--task", REQUEST, "--db", str(tmp_path / "runs.db"), *extra]
    monkeypatch.setattr("sys.argv", [*argv, "--max-training-retries", "-1"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert not (tmp_path / "runs.db").exists()


# Wiring and bounds (interrogate review of #54)


def test_the_fake_run_uses_the_orchestrator_with_its_retry_limit(tmp_path: Path) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(1)
        return Step(State.TRAINING_FAILED, "job crashed")

    handlers = fake_run_handlers(tmp_path / "runs", lambda run_dir: run_dir, max_training_retries=1)
    # The fake run's own config is an existing adapter, which is never trained,
    # so this run asks for a trained candidate.
    handlers[State.REQUEST] = lambda run: Step(
        State.CONFIGURED, "ok", outputs={CONFIG_KEY: TRAINED.model_dump(mode="json")}
    )
    handlers[State.TRAINING] = training
    end = run_request(REQUEST, RunDatabase(tmp_path / "runs.db"), handlers)
    assert end.to_state is State.FAILED
    assert len(attempts) == 2  # One try and one retry.
    assert "retries used up (1 of 1)" in end.reason


def test_a_worst_case_chooser_is_still_capped(db: RunDatabase) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(run.config.base_model)
        return Step(State.TRAINING_FAILED, "job crashed")

    def greedy(failure: TrainingFailure) -> str:
        return "retry" if "retry" in failure.open_options else failure.open_options[0]

    handlers = _handlers(training, config=_with_model("Qwen/Qwen3-14B"))
    handlers[State.TRAINING_FAILED] = training_failed_handler(1, choose=greedy)
    end = run_request(REQUEST_14B, db, handlers, max_steps=500)
    assert end.to_state is State.FAILED
    # (max_retries + 1) tries per model, on each of the three models, and no more.
    assert attempts == ["Qwen/Qwen3-14B"] * 2 + ["Qwen/Qwen3-8B"] * 2 + ["Qwen/Qwen3-4B"] * 2
    assert db.measurements(end.run_id).training_attempts == 6


def test_errors_then_out_of_memory_switch_and_the_count_restarts(db: RunDatabase) -> None:
    script = iter(["error", "error", "out_of_memory", "error", None])

    def training(run: RunContext) -> Step:
        kind = next(script)
        if kind is None:
            return Step(State.AUDIT_RUN, "adapter ready")
        return Step(State.TRAINING_FAILED, kind, outputs={"failure_kind": kind})

    end = run_with_fake_approvals(REQUEST, db, _handlers(training, max_retries=2))
    assert end.to_state is State.DONE
    assert _decisions(db, end.run_id) == ["retry", "retry", "smaller_model", "retry"]
    measured = db.measurements(end.run_id)
    assert (measured.training_attempts, measured.training_retries, measured.model_switches) == (
        5,
        3,
        1,
    )


def test_the_cli_uses_the_orchestrator_without_fake_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    monkeypatch.setattr(cli, "run", lambda *args, **kwargs: seen.append(args[4]) or _done(tmp_path))
    argv = ["tunecheck", "--task", REQUEST, "--db", str(tmp_path / "runs.db")]
    for retries, expected in (("1", State.TRAINING), ("0", State.FAILED)):
        monkeypatch.setattr("sys.argv", [*argv, "--max-training-retries", retries])
        cli.main()
        step = seen[-1][State.TRAINING_FAILED](_at_training_failed())
        assert step.next_state is expected


# not_retryable: a failure that depends on the input, so it repeats


def test_not_retryable_leaves_only_stop_and_says_why() -> None:
    run = _at_training_failed(failure_kind=NOT_RETRYABLE)
    failure = describe_failure(run, 2)
    assert failure.failure_kind == NOT_RETRYABLE
    assert failure.open_options == ("stop",)
    assert set(failure.closed) == {"retry", "smaller_model"}
    step = training_failed_handler(2)(run)
    assert step.next_state is State.FAILED
    assert "stopped after not_retryable on Qwen/Qwen3-8B" in step.reason
    assert "would fail the same way" in step.reason
    assert "not on the model size" in step.reason
    assert step.outputs["decision"] == "stop"
    assert step.outputs["failure_kind"] == NOT_RETRYABLE


@pytest.mark.parametrize("choice", ["retry", "smaller_model"])
def test_a_chooser_cannot_retry_or_switch_after_not_retryable(choice: str) -> None:
    run = _at_training_failed(failure_kind=NOT_RETRYABLE)
    step = training_failed_handler(2, choose=lambda failure: choice)(run)
    assert step.next_state is State.FAILED
    assert step.outputs["decision"] == "refused"
    assert "not one of ['stop']" in step.reason


def test_not_retryable_is_not_logged_as_unknown(caplog: pytest.LogCaptureFixture) -> None:
    run = _at_training_failed(failure_kind=NOT_RETRYABLE)
    with caplog.at_level("WARNING"):
        training_failed_handler(2)(run)
    assert "unknown failure_kind" not in caplog.text


def test_not_retryable_ends_the_run_after_one_training_attempt(db: RunDatabase) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(run.config.base_model)
        return Step(
            State.TRAINING_FAILED,
            "example over the token limit",
            outputs={"failure_kind": NOT_RETRYABLE},
        )

    end = run_request(REQUEST, db, _handlers(training, max_retries=2))
    assert end.to_state is State.FAILED
    assert attempts == ["Qwen/Qwen3-8B"]  # One job, not three, and no smaller model.
    assert "stopped after not_retryable" in end.reason
    assert _decisions(db, end.run_id) == ["stop"]
    assert db.measurements(end.run_id).training_attempts == 1


def test_other_kinds_still_behave_as_before() -> None:
    plain = describe_failure(_at_training_failed(), 2)
    assert plain.open_options == ("retry", "smaller_model", "stop")
    oom = describe_failure(_at_training_failed(failure_kind=OUT_OF_MEMORY), 2)
    assert oom.open_options == ("smaller_model", "stop")


# A model switch must be visible in the record and the summary


def _run_with_switch(db: RunDatabase) -> tuple[str, dict[State, str]]:
    """Run to DONE after 8B runs out of memory; return the run id and the model each state saw."""
    seen: dict[State, str] = {}

    def training(run: RunContext) -> Step:
        if run.config.base_model == "Qwen/Qwen3-8B":
            outputs = {"failure_kind": OUT_OF_MEMORY}
            return Step(State.TRAINING_FAILED, "CUDA out of memory", outputs=outputs)
        return Step(State.AUDIT_RUN, "adapter ready")

    def audit(run: RunContext) -> Step:
        seen[State.AUDIT_RUN] = run.config.base_model
        return Step(State.INVESTIGATE, "scored")

    def investigate(run: RunContext) -> Step:
        seen[State.INVESTIGATE] = run.config.base_model
        return Step(State.REPORT_READY, "report saved")

    handlers = _handlers(training)
    handlers[State.AUDIT_RUN] = audit
    handlers[State.INVESTIGATE] = investigate
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE
    return end.run_id, seen


def test_later_states_see_the_switched_config(db: RunDatabase) -> None:
    run_id, seen = _run_with_switch(db)
    assert seen == {State.AUDIT_RUN: "Qwen/Qwen3-4B", State.INVESTIGATE: "Qwen/Qwen3-4B"}


def test_the_record_shows_the_original_and_the_new_model_and_why(db: RunDatabase) -> None:
    run_id, _ = _run_with_switch(db)
    moves = db.transitions(run_id)
    configs = [m.outputs[CONFIG_KEY]["base_model"] for m in moves if CONFIG_KEY in m.outputs]
    assert configs == ["Qwen/Qwen3-8B", "Qwen/Qwen3-4B"]
    switch = next(m for m in moves if m.from_state is State.TRAINING_FAILED)
    assert switch.reason.startswith("switched from Qwen/Qwen3-8B to Qwen/Qwen3-4B")


def test_the_summary_states_the_switch(db: RunDatabase) -> None:
    run_id, _ = _run_with_switch(db)
    measured = db.measurements(run_id)
    assert (measured.requested_model, measured.final_model) == ("Qwen/Qwen3-8B", "Qwen/Qwen3-4B")
    assert measured.model_switches == 1
    assert "base_model=Qwen/Qwen3-8B->Qwen/Qwen3-4B" in measured.summary()
    assert "model_switches=1" in measured.summary()


def test_the_summary_of_an_unswitched_run_names_one_model(db: RunDatabase) -> None:
    end = run_request(REQUEST, db, _handlers(lambda run: Step(State.AUDIT_RUN, "ok")))
    summary = db.measurements(end.run_id).summary()
    assert "base_model=Qwen/Qwen3-8B " in summary
    assert "->" not in summary


# What TRAINING can read on a retry


def test_a_retry_sees_the_failed_attempts_outputs(db: RunDatabase) -> None:
    seen: list[dict[str, Any]] = []

    def training(run: RunContext) -> Step:
        seen.append(dict(run.outputs.get(State.TRAINING, {})))
        if len(seen) == 1:
            outputs = {"checkpoint": "ckpt/step-100", "failure_kind": ERROR}
            return Step(State.TRAINING_FAILED, "job crashed", outputs=outputs)
        return Step(State.AUDIT_RUN, "adapter ready")

    end = run_with_fake_approvals(REQUEST, db, _handlers(training))
    assert end.to_state is State.DONE
    assert seen[0] == {}
    assert seen[1] == {"checkpoint": "ckpt/step-100", "failure_kind": ERROR}


def test_a_smaller_model_does_not_see_the_larger_models_checkpoint(db: RunDatabase) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def training(run: RunContext) -> Step:
        seen.append((run.config.base_model, dict(run.outputs.get(State.TRAINING, {}))))
        if run.config.base_model == "Qwen/Qwen3-8B":
            outputs = {"checkpoint": "ckpt/8b-step-100", "failure_kind": OUT_OF_MEMORY}
            return Step(State.TRAINING_FAILED, "CUDA out of memory", outputs=outputs)
        return Step(State.AUDIT_RUN, "adapter ready")

    end = run_with_fake_approvals(REQUEST, db, _handlers(training))
    assert end.to_state is State.DONE
    assert seen == [("Qwen/Qwen3-8B", {}), ("Qwen/Qwen3-4B", {})]
    # The failed attempt is still in the record.
    failed = [m for m in db.transitions(end.run_id) if m.from_state is State.TRAINING]
    assert failed[0].outputs["checkpoint"] == "ckpt/8b-step-100"


# The budget, checked before every handler, so before every training job


def _costly_training(attempts: list[int], gpu_usd: float) -> Any:
    def training(run: RunContext) -> Step:
        attempts.append(1)
        return Step(State.TRAINING_FAILED, "job crashed", Usage(gpu_usd=gpu_usd))

    return training


def test_no_retry_starts_once_the_budget_is_spent(db: RunDatabase) -> None:
    attempts: list[int] = []
    handlers = _handlers(_costly_training(attempts, gpu_usd=0.6))
    end = run_request(REQUEST, db, handlers, max_budget_usd=0.5)
    assert end.to_state is State.FAILED
    assert end.reason.startswith("hit the budget")
    assert len(attempts) == 1  # The failed job spent it all; no second job.


def test_a_retry_starts_while_budget_remains(db: RunDatabase) -> None:
    attempts: list[int] = []
    handlers = _handlers(_costly_training(attempts, gpu_usd=0.2), max_retries=5)
    end = run_request(REQUEST, db, handlers, max_budget_usd=0.5)
    assert end.to_state is State.FAILED
    assert end.reason.startswith("hit the budget")
    assert len(attempts) == 3  # 0.2, 0.4, then 0.6 is over 0.5.


def test_a_zero_budget_runs_no_handler(db: RunDatabase) -> None:
    attempts: list[int] = []
    end = run_request(REQUEST, db, _handlers(_costly_training(attempts, 0.0)), max_budget_usd=0)
    assert end.to_state is State.FAILED
    assert end.reason.startswith("hit the budget")
    assert attempts == []


def _done(tmp_path: Path) -> Any:
    """A finished run, so main() returns normally."""
    return run_request(REQUEST, RunDatabase(tmp_path / "done.db"))
