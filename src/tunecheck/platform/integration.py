"""One whole request on workflow 1, built on other sections' fakes.

This is the integration milestone (plan section 10): no GPU and no hosted model.
Each handler calls another section's public interface or fake, so when the real
code arrives, it replaces one handler at a time.

What is fake in these runs, so nobody reads them as results:

- REQUEST uses a fixed config. The orchestrator's request side comes later;
  its failure handling at TRAINING_FAILED is real (orchestrator.py), but the
  fake TRAINING never fails, so a fake run does not reach it.
- AWAITING_APPROVAL approves by itself, and the suite is the draft, not a frozen
  one. The saved outputs say suite_frozen is False.
- AUDIT_RUN runs Sandbox's scripted agents, not models.
- REPORT_READY records no developer decision.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from tunecheck.contracts import CandidateConfig, RunConfig
from tunecheck.platform.database import Usage
from tunecheck.platform.handlers import (
    CONFIG_KEY,
    Handler,
    RunContext,
    Step,
    stub_handlers,
)
from tunecheck.platform.orchestrator import MAX_TRAINING_RETRIES, training_failed_handler
from tunecheck.platform.states import State
from tunecheck.sandbox import load_draft_suite
from tunecheck.sandbox.fakes import FAKE_ADAPTER, WORKFLOW, fake_comparison

logger = logging.getLogger(__name__)

ReportWriter = Callable[[Path], Path]

FAKE_CONFIG = RunConfig(
    base_model="Qwen/Qwen3-8B",
    thinking_mode=False,
    workflow=WORKFLOW,
    candidate=CandidateConfig(source="existing_adapter", adapter=FAKE_ADAPTER),
    precision="n/a",
)


def _write_audit_report(
    run_dir: Path,
) -> Path:
    """Write the report through Audit's public interface.

    Imported here because write_report is not on main until #21 merges. Until
    then, a fake run with this writer ends in FAILED and says why.

    Handlers run at least once: a crash after the report is saved, but before
    the move is, runs INVESTIGATE again. Audit never overwrites a report, so the
    saved one is reused if load_report still accepts it. If it does not, the
    error ends the run in FAILED with the reason.
    """
    from tunecheck.audit import REPORT_FILE, load_report, write_report

    try:
        return write_report(
            run_dir,
            candidate_source="imported",  # The fake adapter is brought in, not trained here.
            dataset_revision=None,  # Only for a trained candidate.
            sealed_mapping_sha256=None,  # Only for a sealed candidate.
        )
    except FileExistsError:
        load_report(run_dir)
        logger.info(f"{run_dir}: reusing the report an earlier attempt saved")
        return run_dir / REPORT_FILE


def fake_run_handlers(
    runs_dir: Path,
    write_report: ReportWriter = _write_audit_report,
    candidate: Literal["regressed", "unchanged"] = "regressed",
    max_training_retries: int = MAX_TRAINING_RETRIES,
) -> dict[State, Handler]:
    """Handlers that take one request through every state on workflow 1.

    Args:
        runs_dir: Each run saves its comparison in runs_dir/<run_id>.
        write_report: Takes a run's folder, and returns the report it saved.
        candidate: Which fake candidate Sandbox runs.
        max_training_retries: Most training retries per model at TRAINING_FAILED.

    Returns:
        One handler per state, ready for run_request.
    """

    def request(
        run: RunContext,
    ) -> Step:
        config = FAKE_CONFIG.model_dump(mode="json")
        return Step(State.CONFIGURED, "fixed workflow 1 config", Usage(), {CONFIG_KEY: config})

    def training(
        run: RunContext,
    ) -> Step:
        return Step(State.AUDIT_RUN, "using the fake adapter", Usage(), {"adapter": FAKE_ADAPTER})

    def suite_frozen(
        run: RunContext,
    ) -> Step:
        suite = load_draft_suite(run.config.workflow)
        outputs = {"suite_ref": suite.ref, "suite_frozen": False}
        return Step(State.AUDIT_RUN, "draft suite with fake approval", Usage(), outputs)

    def audit_run(
        run: RunContext,
    ) -> Step:
        run_dir = runs_dir / run.run_id
        comparison = fake_comparison(candidate, run_id=run.run_id, out_dir=run_dir)
        outputs = {
            "run_dir": str(run_dir),
            "failed_episodes": {
                "base": comparison.base.error_episodes,
                "candidate": comparison.candidate.error_episodes,
            },
        }
        return Step(State.INVESTIGATE, "scored both arms", Usage(), outputs)

    def investigate(
        run: RunContext,
    ) -> Step:
        path = write_report(Path(run.outputs[State.AUDIT_RUN]["run_dir"]))
        return Step(State.REPORT_READY, "report saved", Usage(), {"report_path": str(path)})

    handlers = stub_handlers()
    handlers[State.REQUEST] = request
    handlers[State.TRAINING] = training
    handlers[State.TRAINING_FAILED] = training_failed_handler(max_training_retries)
    handlers[State.SUITE_FROZEN] = suite_frozen
    handlers[State.AUDIT_RUN] = audit_run
    handlers[State.INVESTIGATE] = investigate
    return handlers
