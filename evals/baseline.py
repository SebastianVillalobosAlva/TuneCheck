"""The simpler system you compare against. Required, not optional.

Run it:
    uv run python -m evals.baseline

Without a baseline, 73 percent means nothing, and it may be worse than grep.

Keep the baseline simple, and run it on the same eval set through the same
scorer. BM25, a keyword filter, one prompt and no agents. Pick the thing a
sceptical reader would ask whether you could have done instead, then do it and
measure it.
"""

import argparse
import logging
from pathlib import Path
from typing import Any

from evals.harness import (
    DATASET_PATH,
    DEFAULT_CONFIDENCE,
    _report,
    _write_results,
    evaluate,
    load_dataset,
)

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


def run_one_baseline(
    row: dict,
) -> tuple[Any, bool]:
    """Run the baseline on one example and say whether it was right.

    Not built yet: see the message it raises, and "Baseline: an LLM reads each
    case" in evals/DESIGN.md. Score it exactly the way the system is scored, or
    the comparison is meaningless.

    Args:
        row: One row from the eval set.

    Returns:
        A tuple of (output, correct).
    """
    raise NotImplementedError(
        "The baseline is not built yet. evals/DESIGN.md, 'Baseline: an LLM reads each case', "
        "says what it will do: an LLM decides each case's signals from the base and candidate "
        "transcripts, with the same view the labelers get and no oracle fields or `expected`; "
        "the same counting rule applies, with k chosen separately on the calibration split. "
        "It reports both rates and every candidate where the two disagree. It waits on the "
        "team's choice of hosted model (AGENTS.md, open decisions)."
    )


def main() -> None:
    """Parse arguments, run the baseline, report and save."""
    parser = argparse.ArgumentParser(
        description="Run the baseline against the same eval set as the system.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    uv run python -m evals.baseline
    uv run python -m evals.baseline --limit 20
""",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help=f"Path to the eval set (default: {DATASET_PATH})",
    )
    parser.add_argument("--limit", type=int, help="Only run this many examples")
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Confidence level (default: {DEFAULT_CONFIDENCE})",
    )
    parser.add_argument("--out", type=Path, help="Write results here")
    args = parser.parse_args()

    rows = load_dataset(args.dataset, args.limit)
    summary, records = evaluate(rows, run_one_baseline, "baseline", args.confidence)
    _report(summary, "baseline")
    path = _write_results(summary, records, "baseline", args.out)
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    main()
