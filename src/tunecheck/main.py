"""Entry point for the system.

Run it:
    uv run python -m tunecheck.main --help

Keep main() as control flow: parse arguments, then call into the agents. Business
logic belongs in the section packages under src/tunecheck/ (see each AGENTS.md).
"""

import argparse
import logging

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

MAX_ITERATIONS: int = 20
MAX_BUDGET_USD: float = 1.00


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
        "--debug",
        action="store_true",
        help="Set the log level to DEBUG",
    )
    return parser


def run(
    task: str,
    max_iterations: int = MAX_ITERATIONS,
    max_budget_usd: float = MAX_BUDGET_USD,
) -> str:
    """Run the system on one task.

    TODO: this is yours. Call your agents from here.

    Both limits are arguments rather than constants buried in the loop because
    the eval harness and the benchmarks need to set them.

    Args:
        task: What to do.
        max_iterations: Hard ceiling on loop passes.
        max_budget_usd: Stop once estimated spend reaches this.

    Returns:
        The system's answer.
    """
    raise NotImplementedError("Implement run(): call your agents")


def main() -> None:
    """Parse arguments and run the system."""
    args = _build_parser().parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.task:
        logger.error("no task given; see --help")
        return

    logger.info(f"task: {args.task!r}")
    print(run(args.task, args.max_iterations, args.max_budget_usd))


if __name__ == "__main__":
    main()
