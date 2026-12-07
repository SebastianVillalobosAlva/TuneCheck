"""Case-level interval for the LLM-reader baseline (PR 263 review, Training).

The 54 items are 27 cases x 2 prompt variants, so they are not independent.
This resamples whole cases (20,000 draws, seed 0) and counts cases that pass both,
at least one, or neither prompt variant. Usage:
    python3 case_level_interval.py v2/run1.json
"""

import json
import logging
import math
import random
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


def _wilson(
    k: int,
    n: int,
    z: float = 1.96,
) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def main(
    path: Path,
) -> None:
    """Print per-case pass counts and the case-resampled interval for items right."""
    records = json.loads(path.read_text())["records"]
    cases: dict[str, int] = {}
    for rec in records:
        cases[rec["id"].split("/")[0]] = cases.get(rec["id"].split("/")[0], 0) + int(rec["correct"])
    counts = list(cases.values())
    n_cases = len(counts)
    n_items = len(records)
    rng = random.Random(0)
    draws = sorted(sum(rng.choice(counts) for _ in counts) / n_items for _ in range(20000))
    both = sum(1 for c in counts if c == 2)
    one = sum(1 for c in counts if c == 1)
    none = sum(1 for c in counts if c == 0)
    logger.info("items right: %d of %d", sum(counts), n_items)
    logger.info("cases: %d pass both, %d pass one, %d pass neither", both, one, none)
    logger.info(
        "case-resampled 95%% interval for items right: %.1f-%.1f%%",
        100 * draws[500],
        100 * draws[19500],
    )
    lo, hi = _wilson(both, n_cases)
    logger.info(
        "cases passing both: %d of %d, Wilson %.1f-%.1f%%", both, n_cases, 100 * lo, 100 * hi
    )
    lo, hi = _wilson(both + one, n_cases)
    logger.info(
        "cases passing at least one: %d of %d, Wilson %.1f-%.1f%%",
        both + one,
        n_cases,
        100 * lo,
        100 * hi,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
