"""Training's fake handlers take a run through PREFLIGHT, DATA, and TRAINING."""

import json
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import CandidateConfig, RunConfig
from tunecheck.platform.database import RunDatabase, Transition, Usage
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.handlers import CONFIG_KEY, Handler, RunContext, Step
from tunecheck.platform.integration import FAKE_CONFIG, fake_run_handlers
from tunecheck.platform.states import State
from tunecheck.training.fakes import FAKE_TOTAL_STEPS, fake_training_handlers
from tunecheck.training.job import STATE_FILE, NotRetryableError

TRAIN_CONFIG = FAKE_CONFIG.model_copy(
    update={
        "candidate": CandidateConfig(
            source="train", dataset=f"team/support-data@{'a' * 40}", recipe="qlora_v1"
        )
    }
)


class OutOfMemoryError(Exception):
    """Named like torch's error, which the job matches by name."""


def _retry_while_it_ran(
    run: RunContext,
) -> Step:
    """A stand-in for the orchestrator: retry unless the job refused to run."""
    last = run.outputs[State.TRAINING]
    if last["ran"] and last["failure_kind"] == "error":
        return Step(State.TRAINING, "retry", Usage())
    return Step(State.FAILED, f"stopped: {last['reason']}", Usage())


def _run(
    tmp_path: Path,
    config: RunConfig = TRAIN_CONFIG,
    extra: dict[State, Handler] | None = None,
    choices: dict[State, str] | None = None,
    **options: Any,
) -> tuple[Transition, list[Transition]]:
    """One request through Platform's fake run, with Training's fakes plugged in."""
    handlers = fake_run_handlers(tmp_path / "runs")
    handlers[State.REQUEST] = lambda run: Step(
        State.CONFIGURED, "test config", Usage(), {CONFIG_KEY: config.model_dump(mode="json")}
    )
    handlers[State.TRAINING_FAILED] = _retry_while_it_ran
    handlers.update(fake_training_handlers(tmp_path / "jobs", **options))
    handlers.update(extra or {})
    db = RunDatabase(tmp_path / "runs.db")
    end = run_with_fake_approvals("fine-tune and audit", db, handlers, choices=choices)
    return end, db.transitions(end.run_id)


def _moves(
    rows: list[Transition],
    state: State,
) -> list[Transition]:
    """The saved moves out of one state, oldest first."""
    return [row for row in rows if row.from_state is state]


def test_a_trained_candidate_goes_through_all_three_states_to_done(
    tmp_path: Path,
) -> None:
    end, rows = _run(tmp_path)
    assert end.to_state is State.DONE
    (preflight,), (data,), (training,) = (
        _moves(rows, s) for s in (State.PREFLIGHT, State.DATA, State.TRAINING)
    )
    assert (preflight.to_state, data.to_state, training.to_state) == (
        State.DATA,
        State.TRAINING,
        State.AUDIT_RUN,
    )
    assert preflight.outputs["preflight"]["passed"] is True
    assert data.outputs["data_report"]["status"] == "pass"
    out = training.outputs
    assert (out["status"], out["attempts"], out["steps_done"]) == ("done", 1, FAKE_TOTAL_STEPS)
    assert out["trained"] is True and out["adapter"] == f"fake-adapter-{end.run_id}"
    # The job trained on the dataset the data report named.
    assert Path(out["checkpoint"]).is_dir()
    assert all(row.outputs["fake"] is True for row in (preflight, data, training))


def test_an_existing_adapter_runs_no_training_handler_and_is_not_trained(
    tmp_path: Path,
) -> None:
    # Platform records the moves out of DATA and TRAINING itself (#53), so
    # Training's handlers for those states are never called.
    end, rows = _run(tmp_path, config=FAKE_CONFIG)
    assert end.to_state is State.DONE
    (preflight,) = _moves(rows, State.PREFLIGHT)
    (data,), (training,) = _moves(rows, State.DATA), _moves(rows, State.TRAINING)
    assert preflight.outputs["fake"] is True
    assert "existing adapter" in data.reason and "existing adapter" in training.reason
    assert "fake" not in data.outputs and "fake" not in training.outputs
    assert training.outputs["adapter"] == FAKE_CONFIG.candidate.adapter
    assert not (tmp_path / "jobs").exists()


@pytest.mark.parametrize("state", [State.DATA, State.TRAINING])
def test_a_handler_called_for_an_existing_adapter_fails_and_does_no_work(
    tmp_path: Path,
    state: State,
) -> None:
    step = fake_training_handlers(tmp_path)[state](RunContext("run-1", "request", {}, FAKE_CONFIG))
    assert step.next_state is State.FAILED
    assert "existing adapter" in step.reason
    assert step.outputs == {"fake": True}
    assert not any(tmp_path.iterdir())


def test_a_blocked_preflight_ends_the_run_before_data_or_training(
    tmp_path: Path,
) -> None:
    end, rows = _run(tmp_path, preflight="block")
    assert end.to_state is State.BLOCKED
    assert "no valid tool call" in end.reason
    assert end.outputs["preflight"]["passed"] is False
    assert not _moves(rows, State.DATA) and not _moves(rows, State.TRAINING)


def test_a_dataset_that_needs_review_trains_only_after_the_review(
    tmp_path: Path,
) -> None:
    end, rows = _run(tmp_path, data_status="needs_review")
    assert end.to_state is State.DONE
    first, second = _moves(rows, State.DATA)
    assert first.to_state is State.NEEDS_REVIEW and "no license stated" in first.reason
    assert second.to_state is State.TRAINING and second.outputs["cleared_by_review"] is True
    assert len(_moves(rows, State.TRAINING)) == 1


def test_a_failed_dataset_is_never_trained_on(
    tmp_path: Path,
) -> None:
    # The fake approver clears every review, which sends the run back to DATA.
    # DATA still refuses each time, so the run never trains and, when the
    # approver gives up after its rounds, is still waiting for a person.
    end, rows = _run(tmp_path, data_status="fail")
    assert end.to_state is State.NEEDS_REVIEW
    assert not _moves(rows, State.TRAINING)
    assert all(row.to_state is State.NEEDS_REVIEW for row in _moves(rows, State.DATA))

    end, rows = _run(tmp_path / "stopped", data_status="fail", choices={State.NEEDS_REVIEW: "stop"})
    assert end.to_state is State.BLOCKED
    assert not _moves(rows, State.TRAINING)


def test_a_failed_attempt_is_retried_from_its_checkpoint(
    tmp_path: Path,
) -> None:
    end, rows = _run(tmp_path, fail_attempts={1: RuntimeError("node lost")})
    assert end.to_state is State.DONE
    first, second = _moves(rows, State.TRAINING)
    assert first.to_state is State.TRAINING_FAILED
    assert (first.outputs["failure_kind"], first.outputs["steps_done"]) == ("error", 2)
    assert "node lost" in first.reason
    assert second.to_state is State.AUDIT_RUN
    assert (second.outputs["attempts"], second.outputs["steps_done"]) == (2, FAKE_TOTAL_STEPS)


def test_the_attempt_limit_ends_a_job_that_keeps_failing(
    tmp_path: Path,
) -> None:
    always = {attempt: RuntimeError("flaky") for attempt in range(1, 10)}
    end, rows = _run(tmp_path, fail_attempts=always, max_attempts=2)
    assert end.to_state is State.FAILED
    training = _moves(rows, State.TRAINING)
    # Two attempts ran; the third call was refused by the job, not run.
    assert [row.outputs["ran"] for row in training] == [True, True, False]
    assert "2 of 2 attempts used" in end.reason


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (OutOfMemoryError("CUDA out of memory"), "out_of_memory"),
        (NotRetryableError("example exceeds the token limit"), "not_retryable"),
    ],
)
def test_a_failure_that_would_repeat_reports_its_kind_and_is_not_retried(
    tmp_path: Path,
    error: Exception,
    kind: str,
) -> None:
    end, rows = _run(tmp_path, fail_attempts={1: error})
    assert end.to_state is State.FAILED
    (training,) = _moves(rows, State.TRAINING)
    assert training.to_state is State.TRAINING_FAILED
    assert training.outputs["failure_kind"] == kind


def test_a_training_handler_that_runs_twice_does_not_train_twice(
    tmp_path: Path,
) -> None:
    # Platform's handlers run at least once: call TRAINING again on the same run.
    handler = fake_training_handlers(tmp_path / "jobs")[State.TRAINING]
    report = {"data_report": {"content_digest": f"sha256:{'0' * 64}"}}
    run = RunContext("run-1", "request", {State.DATA: report}, TRAIN_CONFIG)
    first, second = handler(run), handler(run)
    assert first.next_state is second.next_state is State.AUDIT_RUN
    assert (first.outputs["ran"], second.outputs["ran"]) == (True, False)
    assert second.outputs["attempts"] == 1


def test_the_job_records_the_base_revision_and_dataset_the_run_named(
    tmp_path: Path,
) -> None:
    # Hard rule 8: the job's saved spec names the base commit from the run config.
    config = TRAIN_CONFIG.model_copy(update={"base_revision": "ab" * 20})
    digest = f"sha256:{'1' * 64}"
    run = RunContext(
        "run-1", "request", {State.DATA: {"data_report": {"content_digest": digest}}}, config
    )
    step = fake_training_handlers(tmp_path / "jobs")[State.TRAINING](run)
    assert step.next_state is State.AUDIT_RUN
    (state_file,) = (tmp_path / "jobs").rglob(STATE_FILE)
    spec = json.loads(state_file.read_text(encoding="utf-8"))["spec"]
    assert spec["base_revision"] == "ab" * 20
    assert spec["base_model"] == config.base_model
    assert spec["dataset_digest"] == digest


@pytest.mark.parametrize("state", [State.PREFLIGHT, State.DATA, State.TRAINING])
def test_a_handler_reached_with_no_config_fails_the_run_with_a_reason(
    tmp_path: Path,
    state: State,
) -> None:
    step = fake_training_handlers(tmp_path)[state](RunContext("run-1", "request"))
    assert step.next_state is State.FAILED
    assert "no run config" in step.reason


@pytest.mark.parametrize(
    "options",
    [
        {"preflight": "maybe"},
        {"data_status": "ok"},
        {"max_attempts": 0},
        {"max_attempts": True},
    ],
)
def test_bad_options_are_refused(
    tmp_path: Path,
    options: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        fake_training_handlers(tmp_path, **options)
