"""One whole request on workflow 1, built on other sections' fakes.

This is the integration milestone (plan section 10): no GPU and no hosted model.
Each handler calls another section's public interface or fake, so when the real
code arrives, it replaces one handler at a time.

What is fake in these runs, so nobody reads them as results:

- REQUEST uses a fixed config. The orchestrator's request side checks what the
  request names against it (request_reader.py, as on every run); its failure
  handling at TRAINING_FAILED is real (orchestrator.py), but the fake TRAINING
  never fails, so a fake run does not reach it.
- AWAITING_APPROVAL is approved by the fake approver (fake_approver.py), not a
  person: its decision is saved as "fake approver (no person)". The suite is the
  draft, not a frozen one. The saved outputs say suite_frozen is False.
- AUDIT_RUN runs Sandbox's scripted agents, not models.
- REPORT_READY is decided by the fake approver too (keep_baseline), not a developer.
"""

import logging
import shutil
import tempfile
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
from tunecheck.platform.orchestrator import (
    MAX_TRAINING_RETRIES,
    server_error_limit_step,
    training_failed_handler,
)
from tunecheck.platform.states import State
from tunecheck.sandbox import (
    Comparison,
    ServerErrorLimitReached,
    load_comparison,
    load_draft_suite,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox.fakes import FAKE_ADAPTER, WORKFLOW, fake_comparison

logger = logging.getLogger(__name__)

ReportWriter = Callable[[Path], Path]
Comparer = Callable[[Literal["regressed", "unchanged"], str, Path], Comparison]

# What fake_comparison writes into its folder.
_COMPARISON_FILES: tuple[str, ...] = ("base.json", "candidate.json")

# A made-up Hub commit. Fake runs load nothing from the Hub, but RunConfig only
# accepts a full 40-hex commit for the base model, a dataset and an adapter.
FAKE_COMMIT = "0" * 40
FAKE_ADAPTER_REF = f"tunecheck/{FAKE_ADAPTER}@{FAKE_COMMIT}"

FAKE_CONFIG = RunConfig(
    base_model="Qwen/Qwen3-8B",
    base_revision=FAKE_COMMIT,
    thinking_mode=False,
    workflow=WORKFLOW,
    candidate=CandidateConfig(source="existing_adapter", adapter=FAKE_ADAPTER_REF),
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


def _compare_in_a_new_folder(
    candidate: Literal["regressed", "unchanged"],
    run_id: str,
    run_dir: Path,
) -> Comparison:
    """Run the fake comparison into run_dir, which may already hold the cost file.

    fake_comparison only writes into a folder it creates, and a run that waited
    for a person already has its cost_and_latency.json in run_dir. So the
    comparison goes to a fresh sibling folder first, and its files are moved in.
    """
    staging = Path(tempfile.mkdtemp(prefix=f"{run_id}-", dir=run_dir.parent))
    try:
        comparison = fake_comparison(candidate, run_id=run_id, out_dir=staging / "comparison")
        for name in _COMPARISON_FILES:
            (staging / "comparison" / name).replace(run_dir / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return comparison


def _compare_once(
    candidate: Literal["regressed", "unchanged"],
    run_id: str,
    run_dir: Path,
) -> Comparison:
    """Run the fake comparison, or reload it if an earlier attempt saved it.

    Handlers run at least once: a crash after the comparison is saved, but
    before the move is, runs AUDIT_RUN again. fake_comparison cannot resume, so
    a folder with comparison files in it is reloaded through Sandbox's checks.
    One a crash left half-written fails to load, and the run ends in FAILED
    saying which file is missing; resuming it needs resume support in
    fake_comparison (Sandbox). A folder with no comparison files holds only the
    cost file of a run that waited for a person, and the comparison runs as new.
    """
    if not run_dir.exists():
        return fake_comparison(candidate, run_id=run_id, out_dir=run_dir)
    if not any((run_dir / name).exists() for name in _COMPARISON_FILES):
        return _compare_in_a_new_folder(candidate, run_id, run_dir)
    config = load_workflow(WORKFLOW)
    comparison = load_comparison(
        run_dir, config, load_draft_suite(WORKFLOW), load_seed_state(config)
    )
    logger.info(f"{run_dir}: reusing the comparison an earlier attempt saved")
    return comparison


def _arm_counts(
    comparison: Comparison,
    count: Callable[..., int],
) -> dict[str, int]:
    """One count per arm."""
    return {"base": count(comparison.base), "candidate": count(comparison.candidate)}


def fake_run_handlers(
    runs_dir: Path,
    write_report: ReportWriter = _write_audit_report,
    candidate: Literal["regressed", "unchanged"] = "regressed",
    max_training_retries: int = MAX_TRAINING_RETRIES,
    compare: Comparer = _compare_once,
    config: RunConfig = FAKE_CONFIG,
) -> dict[State, Handler]:
    """Handlers that take one request through every state on workflow 1.

    Args:
        runs_dir: Each run saves its comparison in runs_dir/<run_id>.
        write_report: Takes a run's folder, and returns the report it saved.
        candidate: Which fake candidate Sandbox runs.
        max_training_retries: Most training retries per model at TRAINING_FAILED.
        compare: Takes the candidate, the run id and the run's folder, and
            returns the Comparison. A ServerErrorLimitReached it raises ends the
            run in FAILED through server_error_limit_step. Tests swap it.
        config: The config REQUEST saves. The MCP server passes the one its
            preview_run shows, so the two cannot drift apart.

    Returns:
        One handler per state, ready for run_request.
    """

    def request(
        run: RunContext,
    ) -> Step:
        saved = config.model_dump(mode="json")
        return Step(State.CONFIGURED, "fixed workflow 1 config", Usage(), {CONFIG_KEY: saved})

    def training(
        run: RunContext,
    ) -> Step:
        return Step(State.AUDIT_RUN, "using the fake adapter", Usage(), {"adapter": FAKE_ADAPTER})

    def eval_draft(
        run: RunContext,
    ) -> Step:
        # As the served run does: the person sees which suite, and how many cases, they approve.
        suite = load_draft_suite(run.config.workflow)
        outputs = {"suite_ref": suite.ref, "cases": len(suite.cases)}
        reason = f"draft suite {suite.ref} waits for a person"
        return Step(State.AWAITING_APPROVAL, reason, Usage(), outputs)

    def suite_frozen(
        run: RunContext,
    ) -> Step:
        suite = load_draft_suite(run.config.workflow)
        outputs = {"suite_ref": suite.ref, "suite_frozen": False}
        return Step(State.AUDIT_RUN, "draft suite, approved by the fake approver", Usage(), outputs)

    def audit_run(
        run: RunContext,
    ) -> Step:
        run_dir = runs_dir / run.run_id
        try:
            comparison = compare(candidate, run.run_id, run_dir)
        except ServerErrorLimitReached as exc:
            return server_error_limit_step(exc)
        outputs = {
            "run_dir": str(run_dir),
            "suite_ref": comparison.base.suite_ref,
            "cases": len(comparison.base.scores),
            # Episodes that ended in a model error, not cases the model got wrong.
            "model_error_episodes": _arm_counts(comparison, lambda arm: arm.error_episodes),
            "task_successes": _arm_counts(
                comparison, lambda arm: sum(score.task_success for score in arm.scores)
            ),
        }
        # None, not Usage(): the episodes' tokens and seconds are not read yet,
        # so the comparison's spend is unknown, not a real zero.
        return Step(State.INVESTIGATE, "scored both arms", None, outputs)

    def investigate(
        run: RunContext,
    ) -> Step:
        path = write_report(Path(run.outputs[State.AUDIT_RUN]["run_dir"]))
        outputs = {"report_path": str(path), "auditor_mode": "fake"}  # Audit's fake auditor.
        return Step(State.REPORT_READY, "report saved", Usage(), outputs)

    handlers = stub_handlers()
    handlers[State.REQUEST] = request
    handlers[State.TRAINING] = training
    handlers[State.TRAINING_FAILED] = training_failed_handler(max_training_retries)
    handlers[State.EVAL_DRAFT] = eval_draft
    handlers[State.SUITE_FROZEN] = suite_frozen
    handlers[State.AUDIT_RUN] = audit_run
    handlers[State.INVESTIGATE] = investigate
    return handlers
