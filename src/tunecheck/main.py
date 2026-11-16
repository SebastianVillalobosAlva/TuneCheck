"""Entry point for the system.

Run it:
    uv run python -m tunecheck.main --help

Keep main() as control flow: parse arguments, then call into the agents. Business
logic belongs in the section packages under src/tunecheck/ (see each AGENTS.md).
"""

import argparse
import logging
from pathlib import Path

from tunecheck.platform.cost_report import build_cost_report, format_cost_report
from tunecheck.platform.database import RunDatabase, RunNotFoundError, Transition
from tunecheck.platform.graph import MAX_BUDGET_USD, run_request
from tunecheck.platform.handlers import Handler, stub_handlers
from tunecheck.platform.integration import fake_run_handlers
from tunecheck.platform.orchestrator import MAX_TRAINING_RETRIES, training_failed_handler
from tunecheck.platform.states import State

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

MAX_ITERATIONS: int = 20
# Anchored to the repo, so the database does not depend on where you run from.
DB_PATH: Path = Path(__file__).resolve().parents[2] / "runs" / "tunecheck.db"


def _build_parser() -> argparse.ArgumentParser:
    """Build the command line parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compare a base model and its fine-tuned version on the actions they take as agents."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    uv run python -m tunecheck.main --task "..."
    uv run python -m tunecheck.main --task "..." --max-iterations 10 --debug
    uv run python -m tunecheck.main --cost-report RUN_ID

Every request goes through the request guardrail first; a refused one ends
in REJECTED. Until the other sections' code is plugged in, every other state
runs a stub. With --fake-run, a request runs on workflow 1 through Sandbox's
and Audit's fakes.
""",
    )
    parser.add_argument(
        "--task",
        help="The task for the system to carry out",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS,
        help=f"Hard ceiling on agent loop passes (default: {MAX_ITERATIONS})",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=MAX_BUDGET_USD,
        help=f"Stop once estimated spend reaches this (default: {MAX_BUDGET_USD})",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DB_PATH,
        help=f"SQLite file where runs and transitions are saved (default: {DB_PATH})",
    )
    parser.add_argument(
        "--max-training-retries",
        type=int,
        default=MAX_TRAINING_RETRIES,
        help="Most times a failed training job is retried on one model "
        f"(default: {MAX_TRAINING_RETRIES}). --max-iterations also caps a run",
    )
    parser.add_argument(
        "--fake-run",
        action="store_true",
        help="Run on workflow 1 with the other sections' fakes, saved beside the database",
    )
    parser.add_argument(
        "--cost-report",
        metavar="RUN_ID",
        help="Print the cost and latency of a past run from --db, then exit",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Set the log level to DEBUG",
    )
    return parser


def _print_cost_report(
    db_path: Path,
    run_id: str,
) -> None:
    """Print a past run's cost report. Exits non-zero for an empty or unknown run id."""
    if not run_id.strip():
        raise SystemExit("--cost-report needs a run id")
    try:
        report = build_cost_report(RunDatabase(db_path), run_id)
    except RunNotFoundError:
        raise SystemExit(f"no run {run_id!r} in {db_path}") from None
    print(format_cost_report(report))


def run(
    task: str,
    max_iterations: int = MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
    db_path: Path = DB_PATH,
    handlers: dict[State, Handler] | None = None,
    runs_dir: Path | None = None,
) -> Transition:
    """Run the system on one task: take the request through the state machine.

    Both limits are arguments rather than constants buried in the loop because
    the eval harness and the benchmarks need to set them.

    Args:
        task: The developer's request.
        max_iterations: Hard ceiling on state machine steps.
        max_budget_usd: Stop once reported spend reaches this.
        db_path: SQLite file where the run and its transitions are saved.
        handlers: One handler per state. Defaults to the stubs.
        runs_dir: If given, each run's cost_and_latency.json is saved in
            runs_dir/<run_id>. If None, no file is written.

    Returns:
        The move that ended the run: its id, final state, and reason.
    """
    return run_request(
        task,
        RunDatabase(db_path),
        handlers,
        max_steps=max_iterations,
        max_budget_usd=max_budget_usd,
        runs_dir=runs_dir,
    )


def main() -> None:
    """Parse arguments and run the system. Exits non-zero unless the run ended DONE."""
    parser = _build_parser()
    args = parser.parse_args()
    if args.max_training_retries < 0:
        parser.error(f"--max-training-retries must be 0 or more, got {args.max_training_retries}")

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.cost_report is not None:
        _print_cost_report(args.db, args.cost_report)
        return

    if not args.task:
        logger.error("no task given; see --help")
        return

    logger.info(f"task: {args.task!r}")
    retries = args.max_training_retries
    if args.fake_run:
        handlers = fake_run_handlers(args.db.parent, max_training_retries=retries)
    else:
        handlers = stub_handlers()
        handlers[State.TRAINING_FAILED] = training_failed_handler(retries)
    end = run(
        args.task, args.max_iterations, args.max_budget_usd, args.db, handlers, args.db.parent
    )
    print(f"run {end.run_id} ended in {end.to_state}: {end.reason}")
    if end.to_state != State.DONE:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
