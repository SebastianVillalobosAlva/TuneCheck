"""A training job that can stop and continue, with a limit on attempts.

run_training_job runs one attempt of one job. It saves a checkpoint every few
steps and writes what happened to job-state.json in the job's folder. Calling
it again with the same folder continues from the last checkpoint:

- a job that already finished returns its saved result and trains nothing, so
  a TRAINING handler that runs twice (Platform's handlers run at least once)
  does not train twice;
- a job that failed in a way that will fail again (out of memory, a bad input)
  is not run again;
- a job that has used all its attempts is not run again.

The retry itself is the orchestrator's choice at TRAINING_FAILED (plan
section 4). This module makes a retry cheap and bounds it: max_attempts is a
ceiling no caller can pass, whatever the orchestrator decides.

The model code is behind the Trainer protocol, so everything here runs without
a GPU. FakeTrainer is the stand-in for tests and for other sections. A resumed
job gives the same adapter as an unbroken one only if the trainer's checkpoint
holds everything the next step reads: adapter weights, optimizer state, and
random-number state.
"""

import json
import logging
import math
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol

logger = logging.getLogger(__name__)

# Bump when the state file's fields or the rules below change.
JOB_STATE_VERSION: int = 1
STATE_FILE: str = "job-state.json"

Status = Literal["running", "done", "failed"]
FailureKind = Literal["out_of_memory", "not_retryable", "error"]
# Kinds that fail the same way on every attempt, so a retry only costs GPU time.
_FAILS_AGAIN: frozenset[str] = frozenset({"out_of_memory", "not_retryable"})


class NotRetryableError(Exception):
    """Raised by a trainer for a failure that depends on the input, not the attempt.

    Examples: an example longer than the recipe's token limit, or a GPU without
    BF16 support. Training again would fail the same way.
    """


class JobFolderError(ValueError):
    """The job folder holds another job, or a state file from another version."""


class Trainer(Protocol):
    """The model code a job drives. The real one needs a GPU; FakeTrainer does not."""

    def load(
        self,
        checkpoint: Path | None,
    ) -> None:
        """Get ready to train: from a checkpoint folder, or from the start if None."""

    def step(
        self,
        index: int,
    ) -> float:
        """Run training step `index` (from 0) and return its loss."""

    def save(
        self,
        checkpoint: Path,
    ) -> None:
        """Write everything a later load needs into this new folder."""


@dataclass(frozen=True)
class JobSpec:
    """What one job trains. A job folder belongs to exactly one spec.

    Attributes:
        job_id: A name for the job, used in logs.
        base_model: Hub id of the base model.
        base_revision: The base model's full Hub commit hash.
        dataset_digest: The training set's digest, as dataset_digest gives it.
        recipe: The fixed recipe's name, such as "qlora_v1".
        seed: The training seed.
        total_steps: Steps in a whole job.
    """

    job_id: str
    base_model: str
    base_revision: str
    dataset_digest: str
    recipe: str
    seed: int
    total_steps: int


@dataclass(frozen=True)
class JobResult:
    """How a job stands after a call to run_training_job.

    Attributes:
        status: done, or failed. (running appears only in the state file.)
        failure_kind: Why it failed, or None if it is done.
        reason: The same in words, with the step and the error.
        attempts: Attempts started so far, this one included.
        steps_done: Steps saved in a checkpoint. Steps after it are lost.
        training_s: Seconds spent in all attempts, for the training-cost report.
        checkpoint: The newest checkpoint folder, or None if none was saved.
        ran: False if this call trained nothing (finished, or not allowed to run).
    """

    status: Status
    failure_kind: FailureKind | None
    reason: str
    attempts: int
    steps_done: int
    training_s: float
    checkpoint: str | None
    ran: bool

    def outputs(self) -> dict[str, Any]:
        """The result as JSON, in the keys a TRAINING handler hands to Platform."""
        return asdict(self)


@dataclass
class _State:
    """What job-state.json holds between attempts."""

    spec: dict[str, Any]
    status: Status = "running"
    failure_kind: FailureKind | None = None
    reason: str = ""
    attempts: int = 0
    steps_done: int = 0
    training_s: float = 0.0
    checkpoint: str | None = None
    attempt_log: list[dict[str, Any]] = field(default_factory=list)
    state_version: int = JOB_STATE_VERSION


def _write_state(
    job_dir: Path,
    state: _State,
) -> None:
    """Save the state so a crash leaves the old file or the new one, never half of one."""
    temporary = job_dir / f"{STATE_FILE}.tmp"
    temporary.write_text(json.dumps(asdict(state), indent=2) + "\n", encoding="utf-8")
    temporary.replace(job_dir / STATE_FILE)


def _read_state(
    job_dir: Path,
    spec: JobSpec,
) -> _State:
    """Load the folder's state, or start a new one. Another job's folder is refused."""
    path = job_dir / STATE_FILE
    if not path.exists():
        return _State(spec=asdict(spec))
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise JobFolderError(f"{path} cannot be read, so the folder's job is unknown") from error
    if not isinstance(saved, dict):
        raise JobFolderError(f"{path} is not a job state, so the folder's job is unknown")
    if saved.get("state_version") != JOB_STATE_VERSION:
        raise JobFolderError(
            f"{path} was written under state version {saved.get('state_version')!r}, "
            f"not {JOB_STATE_VERSION}"
        )
    if saved.get("spec") != asdict(spec):
        raise JobFolderError(f"{job_dir} holds another job; give this job its own folder")
    return _State(**saved)


def _check_arguments(
    spec: JobSpec,
    checkpoint_every: int,
    max_attempts: int,
) -> None:
    """Refuse limits that are not whole numbers of 1 or more."""
    limits = {
        "total_steps": spec.total_steps,
        "checkpoint_every": checkpoint_every,
        "max_attempts": max_attempts,
    }
    for name, value in limits.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a whole number of 1 or more, got {value!r}")


def _failure_kind(
    error: Exception,
) -> FailureKind:
    """Sort an error from the trainer into the kinds the orchestrator reads."""
    if isinstance(error, NotRetryableError):
        return "not_retryable"
    # torch.cuda.OutOfMemoryError is not imported here, so it is matched by name.
    if isinstance(error, MemoryError) or "OutOfMemory" in type(error).__name__:
        return "out_of_memory"
    return "error"


def _result(
    state: _State,
    ran: bool,
) -> JobResult:
    """The state as the result a caller gets."""
    return JobResult(
        status=state.status,
        failure_kind=state.failure_kind,
        reason=state.reason,
        attempts=state.attempts,
        steps_done=state.steps_done,
        training_s=state.training_s,
        checkpoint=state.checkpoint,
        ran=ran,
    )


def _refusal(
    state: _State,
    max_attempts: int,
) -> tuple[FailureKind, str] | None:
    """The kind and reason this job must not run another attempt, or None if it may."""
    last = state.reason or "the attempt did not finish"
    if state.failure_kind in _FAILS_AGAIN:
        why = f"not run again: the last attempt failed with {state.failure_kind} ({last})"
        return state.failure_kind, why
    if state.attempts >= max_attempts:
        why = f"not run again: {state.attempts} of {max_attempts} attempts used ({last})"
        return state.failure_kind or "error", why
    if state.checkpoint is not None and not Path(state.checkpoint).is_dir():
        return "not_retryable", f"not run again: checkpoint {state.checkpoint} is missing"
    return None


def _save_checkpoint(
    job_dir: Path,
    trainer: Trainer,
    state: _State,
    steps_done: int,
) -> None:
    """Save a checkpoint, point the state at it, then drop the one before."""
    folder = job_dir / "checkpoints" / f"step-{steps_done:06d}"
    temporary = folder.with_name(f"{folder.name}.tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    trainer.save(temporary)
    shutil.rmtree(folder, ignore_errors=True)
    temporary.replace(folder)
    previous = state.checkpoint
    state.steps_done, state.checkpoint = steps_done, str(folder)
    _write_state(job_dir, state)
    if previous is not None and previous != str(folder):
        shutil.rmtree(previous, ignore_errors=True)


def _train(
    job_dir: Path,
    trainer: Trainer,
    state: _State,
    total_steps: int,
    checkpoint_every: int,
) -> None:
    """Run steps from the last checkpoint to the end, saving as it goes.

    Raises:
        NotRetryableError: If a loss is not a finite number.
        Exception: Whatever the trainer raises.
    """
    trainer.load(Path(state.checkpoint) if state.checkpoint else None)
    for index in range(state.steps_done, total_steps):
        loss = trainer.step(index)
        if isinstance(loss, bool) or not isinstance(loss, int | float) or not math.isfinite(loss):
            raise NotRetryableError(f"the loss at step {index} was {loss!r}, not a finite number")
        done = index + 1
        if done % checkpoint_every == 0 or done == total_steps:
            _save_checkpoint(job_dir, trainer, state, done)


def run_training_job(
    spec: JobSpec,
    trainer: Trainer,
    job_dir: Path,
    checkpoint_every: int,
    max_attempts: int,
    clock: Callable[[], float] = time.perf_counter,
) -> JobResult:
    """Run one attempt of a training job, continuing from its last checkpoint.

    Args:
        spec: What the job trains. job_dir must be new or hold this same spec.
        trainer: The model code. It is loaded from the last checkpoint, if any.
        job_dir: The job's folder: its state file and checkpoints.
        checkpoint_every: Steps between checkpoints. The last step always saves.
        max_attempts: Most attempts this job may ever start. 1 means no retry.
        clock: Returns seconds; replaced in tests.

    Returns:
        The job's result. A failed attempt is a result, not an exception, so the
        caller can report failure_kind to the orchestrator.

    Raises:
        ValueError: If a limit is not a whole number of 1 or more.
        JobFolderError: If job_dir holds another job or a state file from
            another version. It is a ValueError.
    """
    _check_arguments(spec, checkpoint_every, max_attempts)
    job_dir.mkdir(parents=True, exist_ok=True)
    state = _read_state(job_dir, spec)
    if state.status == "done":
        logger.info(f"job {spec.job_id}: already done, nothing to train")
        return _result(state, ran=False)
    refusal = _refusal(state, max_attempts)
    if refusal is not None:
        # The state file keeps the last attempt's own reason; only the result says "not run".
        kind, why = refusal
        logger.warning(f"job {spec.job_id}: {why}")
        return replace(_result(state, ran=False), status="failed", failure_kind=kind, reason=why)
    state.attempts += 1
    state.status, state.failure_kind, state.reason = "running", None, ""
    _write_state(job_dir, state)
    started_at, first_step = clock(), state.steps_done
    try:
        _train(job_dir, trainer, state, spec.total_steps, checkpoint_every)
        state.status, state.reason = "done", f"trained {spec.total_steps} steps"
    except Exception as error:
        state.status, state.failure_kind = "failed", _failure_kind(error)
        state.reason = f"{type(error).__name__}: {str(error)[:300]}"
    seconds = clock() - started_at
    state.training_s += seconds
    state.attempt_log.append(
        {
            "attempt": state.attempts,
            "from_step": first_step,
            "to_step": state.steps_done,
            "seconds": seconds,
            "outcome": state.failure_kind or "done",
        }
    )
    _write_state(job_dir, state)
    logger.info(f"job {spec.job_id}: attempt {state.attempts} ended {state.status}: {state.reason}")
    return _result(state, ran=True)


class FakeTrainer:
    """A trainer with no model, for tests and for other sections' fakes.

    Its "weights" are the list of steps it has run. fail_at maps a step to the
    error to raise the first time that step runs; the next attempt passes it.
    """

    def __init__(
        self,
        fail_at: Mapping[int, Exception] | None = None,
        losses: Mapping[int, float] | None = None,
    ) -> None:
        """Set up the fake.

        Args:
            fail_at: Step index to the error raised the first time it runs.
            losses: Step index to the loss it returns; other steps return 1.0.
        """
        self._fail_at = dict(fail_at or {})
        self._losses = dict(losses or {})
        self.steps_run: list[int] = []
        self.loaded_from: list[str | None] = []

    def load(
        self,
        checkpoint: Path | None,
    ) -> None:
        """Take the steps from a checkpoint, or start with none."""
        self.loaded_from.append(str(checkpoint) if checkpoint else None)
        if checkpoint is None:
            self.steps_run = []
            return
        self.steps_run = json.loads((checkpoint / "steps.json").read_text(encoding="utf-8"))

    def step(
        self,
        index: int,
    ) -> float:
        """Run one step, or raise the error planted for it (once)."""
        if index in self._fail_at:
            raise self._fail_at.pop(index)
        self.steps_run.append(index)
        return self._losses.get(index, 1.0)

    def save(
        self,
        checkpoint: Path,
    ) -> None:
        """Write the steps run so far."""
        (checkpoint / "steps.json").write_text(json.dumps(self.steps_run), encoding="utf-8")
