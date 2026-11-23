"""Entry point for the system.

Run it:
    uv run python -m tunecheck.main --help

Keep main() as control flow: parse arguments, then call into the agents. Business
logic belongs in the section packages under src/tunecheck/ (see each AGENTS.md).
"""

import argparse
import logging
from pathlib import Path

from tunecheck.platform.database import RunDatabase, Transition
from tunecheck.platform.graph import run_request
from tunecheck.platform.states import State

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

MAX_ITERATIONS: int = 20
MAX_BUDGET_USD: float = 1.00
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

Until the other sections' code is plugged in, every state runs a stub.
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
        "--debug",
        action="store_true",
        help="Set the log level to DEBUG",
    )
    return parser


def run(
    task: str,
    max_iterations: int = MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
    db_path: Path = DB_PATH,
) -> Transition:
    """Run the system on one task: take the request through the state machine.

    Both limits are arguments rather than constants buried in the loop because
    the eval harness and the benchmarks need to set them.

    Args:
        task: The developer's request.
        max_iterations: Hard ceiling on state machine steps.
        max_budget_usd: Stop once estimated spend reaches this. Not enforced yet:
            the stubs spend nothing. Cost logging is the next Platform item.
        db_path: SQLite file where the run and its transitions are saved.

    Returns:
        The move that ended the run: its id, final state, and reason.
    """
    return run_request(task, RunDatabase(db_path), max_steps=max_iterations)


def main() -> None:
    """Parse arguments and run the system. Exits non-zero unless the run ended DONE."""
    args = _build_parser().parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.task:
        logger.error("no task given; see --help")
        return

    logger.info(f"task: {args.task!r}")
    end = run(args.task, args.max_iterations, args.max_budget_usd, args.db)
    print(f"run {end.run_id} ended in {end.to_state}: {end.reason}")
    if end.to_state != State.DONE:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
