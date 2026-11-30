"""A training job continues from its checkpoint, and stops at its attempt limit."""

import json
from pathlib import Path
from typing import Any

import pytest

from tunecheck.training.job import (
    JOB_STATE_VERSION,
    STATE_FILE,
    FakeTrainer,
    JobSpec,
    NotRetryableError,
    run_training_job,
)

SPEC = JobSpec(
    job_id="job-1",
    base_model="Qwen/Qwen3-8B",
    base_revision="a" * 40,
    dataset_digest=f"sha256:{'b' * 64}",
    recipe="qlora_v1",
    seed=7,
    total_steps=10,
)


class OutOfMemoryError(Exception):
    """Named like torch's error, which the job matches by name."""


def _run(
    trainer: FakeTrainer,
    job_dir: Path,
    spec: JobSpec = SPEC,
    **limits: Any,
):
    options = {"checkpoint_every": 4, "max_attempts": 3} | limits
    return run_training_job(spec, trainer, job_dir, **options)


def _state(
    job_dir: Path,
) -> dict[str, Any]:
    return json.loads((job_dir / STATE_FILE).read_text())


def test_an_unbroken_job_runs_every_step_once_and_saves_the_last(
    tmp_path: Path,
) -> None:
    trainer = FakeTrainer()
    result = _run(trainer, tmp_path)
    assert (result.status, result.failure_kind, result.ran) == ("done", None, True)
    assert (result.attempts, result.steps_done) == (1, 10)
    assert trainer.steps_run == list(range(10))
    # Only the newest checkpoint is kept, and it holds all 10 steps.
    assert [p.name for p in (tmp_path / "checkpoints").iterdir()] == ["step-000010"]
    assert json.loads((Path(result.checkpoint) / "steps.json").read_text()) == list(range(10))
    assert json.loads(json.dumps(result.outputs()))["status"] == "done"


def test_a_failed_attempt_is_a_result_and_the_next_continues_from_the_checkpoint(
    tmp_path: Path,
) -> None:
    first = _run(FakeTrainer(fail_at={6: RuntimeError("node lost")}), tmp_path)
    assert (first.status, first.failure_kind) == ("failed", "error")
    assert "RuntimeError: node lost" in first.reason
    # Steps 4 and 5 ran after the checkpoint at 4, so they are lost.
    assert (first.attempts, first.steps_done) == (1, 4)

    trainer = FakeTrainer()
    second = _run(trainer, tmp_path)
    assert (second.status, second.attempts, second.steps_done) == ("done", 2, 10)
    assert trainer.loaded_from == [str(tmp_path / "checkpoints" / "step-000004")]
    # The resumed job ran steps 4 to 9 only, and ends with the same 10 steps.
    assert trainer.steps_run == list(range(10))
    log = _state(tmp_path)["attempt_log"]
    assert [(a["from_step"], a["to_step"], a["outcome"]) for a in log] == [
        (0, 4, "error"),
        (4, 10, "done"),
    ]


def test_a_failure_before_any_checkpoint_starts_again_from_zero(
    tmp_path: Path,
) -> None:
    first = _run(FakeTrainer(fail_at={2: RuntimeError("boom")}), tmp_path)
    assert (first.steps_done, first.checkpoint) == (0, None)
    trainer = FakeTrainer()
    assert _run(trainer, tmp_path).status == "done"
    assert trainer.loaded_from == [None]


def test_a_finished_job_is_not_trained_again(
    tmp_path: Path,
) -> None:
    done = _run(FakeTrainer(), tmp_path)
    trainer = FakeTrainer()
    again = _run(trainer, tmp_path)
    assert (again.status, again.ran, again.attempts) == ("done", False, 1)
    assert trainer.loaded_from == [] and trainer.steps_run == []
    assert again.checkpoint == done.checkpoint and again.training_s == done.training_s


def test_the_attempt_limit_stops_a_job_that_keeps_failing(
    tmp_path: Path,
) -> None:
    for attempt in (1, 2):
        result = _run(FakeTrainer(fail_at={1: RuntimeError("flaky")}), tmp_path, max_attempts=2)
        assert (result.ran, result.attempts, result.failure_kind) == (True, attempt, "error")
    trainer = FakeTrainer()
    refused = _run(trainer, tmp_path, max_attempts=2)
    assert (refused.status, refused.ran, refused.attempts) == ("failed", False, 2)
    assert "2 of 2 attempts used" in refused.reason and "flaky" in refused.reason
    assert trainer.steps_run == []
    # Asking again changes nothing: no attempt is added and the saved reason is the real one.
    assert _run(FakeTrainer(), tmp_path, max_attempts=2).reason == refused.reason
    assert _state(tmp_path)["attempts"] == 2
    assert _state(tmp_path)["reason"] == "RuntimeError: flaky"


def test_one_attempt_allowed_means_no_retry(
    tmp_path: Path,
) -> None:
    _run(FakeTrainer(fail_at={1: RuntimeError("x")}), tmp_path, max_attempts=1)
    assert _run(FakeTrainer(), tmp_path, max_attempts=1).ran is False


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (OutOfMemoryError("CUDA out of memory"), "out_of_memory"),
        (MemoryError(), "out_of_memory"),
        (NotRetryableError("example exceeds the token limit"), "not_retryable"),
    ],
)
def test_a_failure_that_would_repeat_is_never_run_again(
    tmp_path: Path,
    error: Exception,
    kind: str,
) -> None:
    first = _run(FakeTrainer(fail_at={5: error}), tmp_path)
    assert (first.status, first.failure_kind, first.attempts) == ("failed", kind, 1)
    trainer = FakeTrainer()
    again = _run(trainer, tmp_path)
    assert (again.status, again.failure_kind, again.ran, again.attempts) == (
        "failed",
        kind,
        False,
        1,
    )
    assert f"failed with {kind}" in again.reason
    assert trainer.steps_run == []


@pytest.mark.parametrize("loss", [float("nan"), float("inf"), None, "0.5", True])
def test_a_loss_that_is_not_a_finite_number_fails_the_job_for_good(
    tmp_path: Path,
    loss: Any,
) -> None:
    result = _run(FakeTrainer(losses={3: loss}), tmp_path)
    assert (result.status, result.failure_kind) == ("failed", "not_retryable")
    assert "step 3" in result.reason
    assert result.steps_done == 0


def test_an_interrupted_attempt_counts_and_then_continues(
    tmp_path: Path,
) -> None:
    # A killed process raises nothing the job catches, so the state stays "running".
    with pytest.raises(KeyboardInterrupt):
        _run(FakeTrainer(fail_at={6: KeyboardInterrupt()}), tmp_path)
    assert (_state(tmp_path)["status"], _state(tmp_path)["attempts"]) == ("running", 1)
    trainer = FakeTrainer()
    result = _run(trainer, tmp_path)
    assert (result.status, result.attempts) == ("done", 2)
    assert trainer.steps_run == list(range(10))


def test_an_interrupted_job_with_no_attempts_left_is_a_recorded_failure(
    tmp_path: Path,
) -> None:
    with pytest.raises(KeyboardInterrupt):
        _run(FakeTrainer(fail_at={6: KeyboardInterrupt()}), tmp_path, max_attempts=1)
    result = _run(FakeTrainer(), tmp_path, max_attempts=1)
    assert (result.status, result.failure_kind, result.ran) == ("failed", "error", False)
    assert "did not finish" in result.reason


def test_a_missing_checkpoint_is_a_recorded_failure_not_a_fresh_start(
    tmp_path: Path,
) -> None:
    first = _run(FakeTrainer(fail_at={6: RuntimeError("x")}), tmp_path)
    Path(first.checkpoint).rename(tmp_path / "moved")
    trainer = FakeTrainer()
    result = _run(trainer, tmp_path)
    assert (result.status, result.failure_kind, result.ran) == ("failed", "not_retryable", False)
    assert "is missing" in result.reason and trainer.steps_run == []


def test_a_folder_that_holds_another_job_is_refused(
    tmp_path: Path,
) -> None:
    _run(FakeTrainer(), tmp_path)
    for change in ({"dataset_digest": f"sha256:{'c' * 64}"}, {"seed": 8}, {"total_steps": 12}):
        other = JobSpec(**(SPEC.__dict__ | change))
        with pytest.raises(ValueError, match="holds another job"):
            _run(FakeTrainer(), tmp_path, spec=other)


def test_a_state_file_from_another_version_is_refused(
    tmp_path: Path,
) -> None:
    _run(FakeTrainer(), tmp_path)
    state = _state(tmp_path) | {"state_version": JOB_STATE_VERSION + 1}
    (tmp_path / STATE_FILE).write_text(json.dumps(state))
    with pytest.raises(ValueError, match="state version"):
        _run(FakeTrainer(), tmp_path)


@pytest.mark.parametrize(
    "limits",
    [
        {"checkpoint_every": 0},
        {"checkpoint_every": 2.5},
        {"max_attempts": 0},
        {"max_attempts": True},
        {"max_attempts": "3"},
    ],
)
def test_bad_limits_are_refused_before_anything_is_written(
    tmp_path: Path,
    limits: dict[str, Any],
) -> None:
    job_dir = tmp_path / "job"
    with pytest.raises(ValueError, match="whole number of 1 or more"):
        _run(FakeTrainer(), job_dir, **limits)
    assert not job_dir.exists()


def test_a_job_with_no_steps_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="total_steps"):
        _run(FakeTrainer(), tmp_path / "job", spec=JobSpec(**(SPEC.__dict__ | {"total_steps": 0})))


def test_training_time_adds_up_across_attempts(
    tmp_path: Path,
) -> None:
    ticks = iter([0.0, 5.0, 100.0, 107.5])
    options = {"checkpoint_every": 4, "max_attempts": 3, "clock": lambda: next(ticks)}
    first = run_training_job(SPEC, FakeTrainer(fail_at={6: RuntimeError("x")}), tmp_path, **options)
    second = run_training_job(SPEC, FakeTrainer(), tmp_path, **options)
    assert (first.training_s, second.training_s) == (5.0, 12.5)
    assert [a["seconds"] for a in _state(tmp_path)["attempt_log"]] == [5.0, 7.5]


def test_a_checkpoint_step_larger_than_the_job_still_saves_the_last_step(
    tmp_path: Path,
) -> None:
    result = _run(FakeTrainer(), tmp_path, checkpoint_every=1000)
    assert (result.status, result.steps_done) == ("done", 10)
