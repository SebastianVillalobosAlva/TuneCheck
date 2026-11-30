"""Training's fake PREFLIGHT, DATA, and TRAINING handlers (team rule 4).

fake_training_handlers returns one handler per state, in the shape Platform's
run_request takes. They need no GPU, no model, and no dataset. Each makes the
moves the real handler will make and saves outputs under the keys the real one
will use, so swapping in real code is one line per state.

What is fake, so nobody reads a run on these as a result:

- PREFLIGHT runs no model. It passes or blocks as the caller asks.
- DATA checks no dataset. It returns fake_data_report with the status asked for.
- TRAINING trains nothing. It runs the real job code (run_training_job) around
  FakeTrainer, so checkpoints, continuing, and the attempt limit are real.

An existing adapter never reaches the DATA or TRAINING handler: Platform records
those two moves itself and runs no handler there (#53). If one of these handlers
is called for an existing adapter anyway, it fails the run with a reason and
neither checks data nor trains.

Every output dict carries "fake": True.
"""

import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from tunecheck.platform.database import Usage
from tunecheck.platform.handlers import Handler, RunContext, Step
from tunecheck.platform.states import State
from tunecheck.training.data_check import Status, fake_data_report
from tunecheck.training.job import STATE_FILE, FakeTrainer, JobSpec, run_training_job

logger = logging.getLogger(__name__)

FAKE_TOTAL_STEPS: int = 6
FAKE_CHECKPOINT_EVERY: int = 2
# The step a planted failure happens at: after the first checkpoint, before the second.
_FAIL_STEP: int = 3


def _no_config(
    state: State,
) -> Step:
    """The step for a handler reached before REQUEST set the run's config."""
    return Step(State.FAILED, f"{state} reached with no run config", Usage(), {"fake": True})


def _not_for_existing_adapter(
    state: State,
) -> Step:
    """The step for a DATA or TRAINING handler called for an existing adapter."""
    reason = f"{state} handler called for an existing adapter; Platform records that move itself"
    return Step(State.FAILED, reason, Usage(), {"fake": True})


def _attempts_started(
    job_dir: Path,
) -> int:
    """Attempts the job in this folder has started, or 0 if it has none."""
    path = job_dir / STATE_FILE
    if not path.exists():
        return 0
    return int(json.loads(path.read_text(encoding="utf-8"))["attempts"])


def _fake_preflight(
    outcome: Literal["pass", "block"],
) -> Handler:
    """A PREFLIGHT handler that passes, or blocks with a reason."""

    def handler(
        run: RunContext,
    ) -> Step:
        if run.config is None:
            return _no_config(State.PREFLIGHT)
        passed = outcome == "pass"
        reasons = [] if passed else ["fake preflight: the base model made no valid tool call"]
        result = {
            "passed": passed,
            "reasons": reasons,
            "checks": {"workflow_supported": True, "tool_use": passed, "memory": True},
            "workflow": run.config.workflow,
            "base_model": run.config.base_model,
            "preflight_version": "fake",
        }
        outputs = {"preflight": result, "fake": True}
        if passed:
            return Step(State.DATA, "fake preflight passed", Usage(), outputs)
        return Step(State.BLOCKED, reasons[0], Usage(), outputs)

    return handler


def _fake_data(
    status: Status,
) -> Handler:
    """A DATA handler that reports the status asked for.

    pass moves to TRAINING. needs_review and fail move to NEEDS_REVIEW. When a
    person has cleared a needs_review dataset (the run has been through
    NEEDS_REVIEW), DATA moves on to TRAINING. A failed dataset is never
    cleared: the reviewer's move is BLOCKED.
    """

    def handler(
        run: RunContext,
    ) -> Step:
        if run.config is None:
            return _no_config(State.DATA)
        if run.config.candidate.source != "train":
            return _not_for_existing_adapter(State.DATA)
        report = fake_data_report(status)
        outputs = {"data_report": report.to_json(), "fake": True}
        reviewed = State.NEEDS_REVIEW in run.outputs
        if status == "pass":
            return Step(State.TRAINING, "fake data check passed", Usage(), outputs)
        if status == "needs_review" and reviewed:
            outputs["cleared_by_review"] = True
            return Step(State.TRAINING, "fake dataset cleared by review", Usage(), outputs)
        details = "; ".join(finding.detail for finding in report.findings)
        return Step(State.NEEDS_REVIEW, f"fake data check {status}: {details}", Usage(), outputs)

    return handler


def _fake_training(
    jobs_dir: Path,
    fail_attempts: Mapping[int, Exception],
    max_attempts: int,
) -> Handler:
    """A TRAINING handler that runs the real job code around FakeTrainer."""

    def handler(
        run: RunContext,
    ) -> Step:
        config = run.config
        if config is None:
            return _no_config(State.TRAINING)
        if config.candidate.source != "train":
            return _not_for_existing_adapter(State.TRAINING)
        report = run.outputs.get(State.DATA, {}).get("data_report") or {}
        # One folder per model: after a switch to a smaller model, the job starts new.
        job_dir = jobs_dir / run.run_id / re.sub(r"[^A-Za-z0-9.-]+", "_", config.base_model)
        spec = JobSpec(
            job_id=f"{run.run_id}-{config.base_model}",
            base_model=config.base_model,
            base_revision=config.base_revision,
            dataset_digest=str(report.get("content_digest")),
            recipe=str(config.candidate.recipe),
            seed=0,
            total_steps=FAKE_TOTAL_STEPS,
        )
        attempt = _attempts_started(job_dir) + 1
        planted = fail_attempts.get(attempt)
        trainer = FakeTrainer(fail_at={_FAIL_STEP: planted} if planted is not None else None)
        result = run_training_job(spec, trainer, job_dir, FAKE_CHECKPOINT_EVERY, max_attempts)
        outputs: dict[str, Any] = result.outputs() | {"trained": True, "fake": True}
        if result.status == "done":
            outputs["adapter"] = f"fake-adapter-{run.run_id}"
            return Step(State.AUDIT_RUN, f"fake training: {result.reason}", Usage(), outputs)
        return Step(State.TRAINING_FAILED, f"fake training: {result.reason}", Usage(), outputs)

    return handler


def fake_training_handlers(
    jobs_dir: Path,
    preflight: Literal["pass", "block"] = "pass",
    data_status: Status = "pass",
    fail_attempts: Mapping[int, Exception] | None = None,
    max_attempts: int = 3,
) -> dict[State, Handler]:
    """Training's fake handlers for PREFLIGHT, DATA, and TRAINING.

    Use them with Platform's handlers:

        handlers = fake_run_handlers(runs_dir)
        handlers.update(fake_training_handlers(runs_dir / "jobs"))
        run_request("...", db, handlers)

    Args:
        jobs_dir: Fake training jobs save their state and checkpoints under it.
        preflight: "pass" moves on to DATA; "block" ends the run in BLOCKED.
        data_status: The data report to fake: pass, needs_review, or fail.
        fail_attempts: Attempt number (from 1) to the error that attempt raises.
            The attempts not named succeed. Empty means training succeeds.
        max_attempts: Most attempts one job may start, as in run_training_job.

    Returns:
        One handler each for PREFLIGHT, DATA, and TRAINING.

    Raises:
        ValueError: If preflight or data_status is not one of its values, or
            max_attempts is not a whole number of 1 or more.
    """
    if preflight not in ("pass", "block"):
        raise ValueError(f"preflight must be pass or block, got {preflight!r}")
    if data_status not in ("pass", "needs_review", "fail"):
        raise ValueError(f"data_status must be pass, needs_review, or fail, got {data_status!r}")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError(f"max_attempts must be a whole number of 1 or more, got {max_attempts!r}")
    return {
        State.PREFLIGHT: _fake_preflight(preflight),
        State.DATA: _fake_data(data_status),
        State.TRAINING: _fake_training(jobs_dir, dict(fail_attempts or {}), max_attempts),
    }
