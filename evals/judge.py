"""An LLM judge, and the agreement check that makes it trustworthy.

Run it:
    uv run python -m evals.judge --check-agreement

If an LLM scores your output, score a sample yourself and report how often you
and the judge agree. Until you check it, you do not know what its scores mean.

The agreement check is the deliverable here, not the judge. Report the number in
the paper. Below roughly 0.8, your judge is measuring something other than what
you think it is.
"""

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

HUMAN_SCORES_PATH: Path = Path("evals/dataset/human_scores.jsonl")
MIN_HAND_SCORED: int = 30


def _load_jsonl(
    path: Path,
) -> list[dict]:
    """Read a JSONL file into a list of dicts.

    Args:
        path: File to read.

    Returns:
        The rows, in file order.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _agreement(
    pairs: list[tuple[bool, bool]],
) -> dict:
    """Compare judge verdicts against human verdicts.

    Reports raw agreement plus the confusion counts, because the direction of
    disagreement matters. A judge that is generous in one direction inflates
    your scores in a way a single agreement number hides.

    Args:
        pairs: One (human, judge) tuple per hand-scored example.

    Returns:
        A dict with the agreement rate and the four confusion counts.
    """
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": 0.0}

    agree = sum(1 for h, j in pairs if h == j)
    return {
        "n": n,
        "agreement": agree / n,
        "both_pass": sum(1 for h, j in pairs if h and j),
        "both_fail": sum(1 for h, j in pairs if not h and not j),
        "judge_too_generous": sum(1 for h, j in pairs if not h and j),
        "judge_too_harsh": sum(1 for h, j in pairs if h and not j),
    }


def judge_one(
    row: dict,
    output: str,
) -> bool:
    """Ask the judge model whether one output is acceptable.

    TODO: this is yours. Keep the rubric in the prompt short and concrete, and
    keep it in version control so the paper can quote it.

    Args:
        row: The eval row, for the input and the expected answer.
        output: What your system produced.

    Returns:
        True if the judge accepts the output.
    """
    raise NotImplementedError("Implement judge_one: call the judge model with a rubric")


def check_agreement(
    path: Path = HUMAN_SCORES_PATH,
) -> dict:
    """Compare the judge against your hand-scored sample.

    Expects one JSON object per line with at least:

        {"id": "001", "output": "...", "human_pass": true}

    Args:
        path: Path to the hand-scored sample.

    Returns:
        The agreement report from _agreement.
    """
    rows = _load_jsonl(path)
    if len(rows) < MIN_HAND_SCORED:
        logger.warning(
            f"only {len(rows)} hand-scored examples; EVALUATION.md asks for at least "
            f"{MIN_HAND_SCORED}"
        )

    pairs: list[tuple[bool, bool]] = []
    for row in rows:
        pairs.append((bool(row["human_pass"]), judge_one(row, row.get("output", ""))))

    return _agreement(pairs)


def main() -> None:
    """Parse arguments and run the agreement check."""
    parser = argparse.ArgumentParser(
        description="An LLM judge and its agreement check.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    # hand-score at least 30 examples into evals/dataset/human_scores.jsonl, then:
    uv run python -m evals.judge --check-agreement
""",
    )
    parser.add_argument(
        "--check-agreement",
        action="store_true",
        help="Compare the judge against your hand-scored sample",
    )
    parser.add_argument(
        "--human-scores",
        type=Path,
        default=HUMAN_SCORES_PATH,
        help=f"Hand-scored sample (default: {HUMAN_SCORES_PATH})",
    )
    args = parser.parse_args()

    if not args.check_agreement:
        parser.print_help()
        return

    report = check_agreement(args.human_scores)

    print("\njudge agreement")
    print(f"  n                  : {report['n']}")
    print(f"  agreement          : {report['agreement']:.3f}")
    print(f"  judge too generous : {report.get('judge_too_generous', 0)}")
    print(f"  judge too harsh    : {report.get('judge_too_harsh', 0)}")
    if report["agreement"] < 0.8:
        print("\n  below 0.8: your judge is not measuring what you think. Fix the rubric.")


if __name__ == "__main__":
    main()
