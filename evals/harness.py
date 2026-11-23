"""Run the eval set against your system and report scores with confidence intervals.

Run it:
    uv run python -m evals.harness
    uv run python -m evals.harness --limit 20 --out evals/results/run.json

This file is a skeleton. Two functions are yours to fill in: `load_dataset` and
`run_one`. Everything else, including the statistics and the results file, works
as given.

Why the confidence interval is not optional: a rate without n beside it cannot be
compared to anything. Twenty questions cannot separate 80 percent from 60 percent,
and a reviewer who sees a bare percentage assumes the worst.
"""

import argparse
import json
import logging
import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

DATASET_PATH: Path = Path("evals/dataset/eval_set.jsonl")
RESULTS_DIR: Path = Path("evals/results")
DEFAULT_CONFIDENCE: float = 0.95

# z for a two-sided normal interval, by confidence level
Z_SCORES: dict[float, float] = {0.90: 1.645, 0.95: 1.960, 0.99: 2.576}


def _wilson_interval(
    successes: int,
    n: int,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it stays inside [0, 1] and
    behaves at small n, which is exactly where class projects live.

    Args:
        successes: Number of successes.
        n: Number of trials.
        confidence: Confidence level. One of the keys of Z_SCORES.

    Returns:
        The (low, high) bounds as proportions. Returns (0.0, 0.0) when n is 0.

    Example:
        >>> low, high = _wilson_interval(137, 200)
        >>> round(low, 3), round(high, 3)
        (0.618, 0.745)
    """
    if n == 0:
        return (0.0, 0.0)

    z = Z_SCORES.get(confidence, Z_SCORES[DEFAULT_CONFIDENCE])
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _summarize(
    records: list[dict],
    confidence: float,
) -> dict:
    """Aggregate per-example records into the numbers you put in the paper.

    Args:
        records: One dict per example, each with a boolean "correct" key and a
            float "latency_s" key.
        confidence: Confidence level for the interval.

    Returns:
        A summary dict with n, the score, the interval, and latency percentiles.
    """
    n = len(records)
    successes = sum(1 for r in records if r.get("correct"))
    low, high = _wilson_interval(successes, n, confidence)

    latencies = sorted(r.get("latency_s", 0.0) for r in records)

    def pct(q: float) -> float:
        if not latencies:
            return 0.0
        return latencies[min(len(latencies) - 1, int(q * len(latencies)))]

    return {
        "n": n,
        "successes": successes,
        "score": successes / n if n else 0.0,
        "confidence": confidence,
        "ci_low": low,
        "ci_high": high,
        "latency_p50_s": pct(0.50),
        "latency_p95_s": pct(0.95),
    }


def _write_results(
    summary: dict,
    records: list[dict],
    label: str,
    out_path: Path | None,
) -> Path:
    """Write a timestamped results file and return where it went.

    Args:
        summary: Output of _summarize.
        records: Per-example records.
        label: What produced these numbers, for example "system" or "baseline".
        out_path: Explicit destination, or None to auto-name inside RESULTS_DIR.

    Returns:
        The path written.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_path or RESULTS_DIR / f"{label}-{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "label": label,
        "timestamp_utc": stamp,
        "summary": summary,
        "records": records,
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def _report(
    summary: dict,
    label: str,
) -> None:
    """Print the summary in the shape the paper needs.

    Args:
        summary: Output of _summarize.
        label: What produced these numbers.
    """
    print(f"\n{label}")
    print(f"  score      : {summary['score']:.3f} (n={summary['n']})")
    print(
        f"  {int(summary['confidence'] * 100)}% CI    : "
        f"{summary['ci_low']:.3f} to {summary['ci_high']:.3f}"
    )
    print(
        f"  latency    : p50 {summary['latency_p50_s']:.2f}s, p95 {summary['latency_p95_s']:.2f}s"
    )
    print(
        f"\n  for the paper: {summary['score'] * 100:.1f}% "
        f"(n={summary['n']}, {int(summary['confidence'] * 100)}% CI "
        f"{summary['ci_low'] * 100:.1f}-{summary['ci_high'] * 100:.1f})"
    )


def load_dataset(
    path: Path = DATASET_PATH,
    limit: int | None = None,
) -> list[dict]:
    """Load the eval set.

    TODO: this is yours. One JSON object per line. The only keys this harness
    needs are an input and whatever your scorer compares against, so a minimal
    row looks like:

        {"id": "001", "input": "...", "expected": "..."}

    Add whatever else your project needs. Document the provenance of every
    field in evals/dataset/README.md, because "who made these labels" is a
    graded question.

    Args:
        path: Path to the JSONL eval set.
        limit: Stop after this many rows, for a fast loop while developing.

    Returns:
        The rows, in file order.

    Raises:
        FileNotFoundError: If the eval set does not exist yet.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No eval set at {path}. Create it before you build the system, not after. "
            f"See EVALUATION.md."
        )

    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break

    logger.info(f"loaded {len(rows)} eval examples from {path}")
    return rows


def run_one(
    row: dict,
) -> tuple[Any, bool]:
    """Run your system on one example and say whether it was right.

    TODO: this is yours, and it is the only place your system is called.

    Return the output and a boolean. How you decide the boolean is a design
    decision you have to defend: exact match, a rubric, a judge from
    evals/judge.py. Whatever you choose, EVALUATION.md asks you to be able to
    say what the metric shows when your system fails.

    Args:
        row: One row from load_dataset.

    Returns:
        A tuple of (output, correct).
    """
    raise NotImplementedError(
        "Implement run_one: call your system on row['input'] and score the result"
    )


def evaluate(
    rows: list[dict],
    runner: Callable[[dict], tuple[Any, bool]] = run_one,
    label: str = "system",
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[dict, list[dict]]:
    """Run every example through a runner and collect per-example records.

    Shared by the harness and the baseline, so both are scored identically. That
    is the point of a baseline: same set, same scorer, different system.

    Args:
        rows: Eval examples.
        runner: Callable taking a row and returning (output, correct).
        label: What is being evaluated, for logging.
        confidence: Confidence level for the interval.

    Returns:
        A tuple of (summary, records).
    """
    records: list[dict] = []

    for index, row in enumerate(rows, start=1):
        started = time.time()
        try:
            output, correct = runner(row)
            error = None
        except Exception as exc:  # noqa: BLE001 - a crash is a failed example
            logger.exception(f"{label}: example {row.get('id', index)} raised")
            output, correct, error = None, False, str(exc)

        records.append(
            {
                "id": row.get("id", str(index)),
                "input": row.get("input"),
                "expected": row.get("expected"),
                "output": output,
                "correct": bool(correct),
                "latency_s": round(time.time() - started, 3),
                "error": error,
            }
        )

        if index % 10 == 0:
            logger.info(f"{label}: {index}/{len(rows)} done")

    return _summarize(records, confidence), records


def main() -> None:
    """Parse arguments, run the eval set, report and save."""
    parser = argparse.ArgumentParser(
        description="Run the eval set against your system.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    # the whole set
    uv run python -m evals.harness

    # a fast loop while developing
    uv run python -m evals.harness --limit 20

    # the baseline, for comparison
    uv run python -m evals.baseline
""",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help=f"Path to the eval set (default: {DATASET_PATH})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Only run this many examples",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        choices=sorted(Z_SCORES),
        help=f"Confidence level (default: {DEFAULT_CONFIDENCE})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Write results here instead of an auto-named file",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Set the log level to DEBUG",
    )
    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    rows = load_dataset(args.dataset, args.limit)
    summary, records = evaluate(rows, run_one, "system", args.confidence)
    _report(summary, "system")
    path = _write_results(summary, records, "system", args.out)
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    main()
