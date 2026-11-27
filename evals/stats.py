"""Statistics for the evals: pure functions, no I/O.

Every rate in a TuneCheck report carries its n and a 95% interval, in one shape:
`68.5% (n=200, 95% CI 61.8-74.5)`. With n = 0 there is no rate, and these
functions say so instead of returning a zero that looks like a result.
"""

import math
from collections.abc import Mapping

DEFAULT_CONFIDENCE: float = 0.95

# z for a two-sided normal interval, by confidence level
Z_SCORES: dict[float, float] = {0.90: 1.645, 0.95: 1.960, 0.99: 2.576}


def wilson_interval(
    successes: int,
    n: int,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it stays inside [0, 1] and
    behaves at small n.

    Args:
        successes: Number of successes, from 0 to n.
        n: Number of trials.
        confidence: Confidence level. One of the keys of Z_SCORES.

    Returns:
        The (low, high) bounds as proportions, or None when n is 0 (there is no
        rate to put an interval around).

    Raises:
        ValueError: If successes is negative or larger than n, or confidence is
            not one of the keys of Z_SCORES.
    """
    if confidence not in Z_SCORES:
        raise ValueError(f"confidence must be one of {sorted(Z_SCORES)}, got {confidence!r}")
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"need 0 <= successes <= n, got {successes} of {n}")
    if n == 0:
        return None

    z = Z_SCORES[confidence]
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def drop_one_range(
    successes_by_group: Mapping[str, int],
    totals_by_group: Mapping[str, int],
) -> tuple[float, float] | None:
    """The lowest and highest pooled rate after dropping any one group.

    DESIGN, "Uncertainty": "The range after dropping any one source, so a result
    that rests on one source shows." Each group is dropped in turn and the rate
    is the pooled successes over the pooled total of the groups that remain.

    Args:
        successes_by_group: Successes in each group, keyed by group name.
        totals_by_group: Trials in each group, with the same keys.

    Returns:
        (lowest, highest) rate, or None when there are fewer than 2 groups or
        every drop leaves nothing to rate.

    Raises:
        ValueError: If the two mappings have different keys, or a group has
            more successes than trials.
    """
    if set(successes_by_group) != set(totals_by_group):
        raise ValueError("successes_by_group and totals_by_group need the same groups")
    for group, total in totals_by_group.items():
        if not 0 <= successes_by_group[group] <= total:
            raise ValueError(f"group {group!r}: {successes_by_group[group]} of {total}")
    if len(totals_by_group) < 2:
        return None

    rates = []
    for dropped in totals_by_group:
        left = [group for group in totals_by_group if group != dropped]
        total = sum(totals_by_group[group] for group in left)
        if total:
            rates.append(sum(successes_by_group[group] for group in left) / total)
    if not rates:
        return None
    return (min(rates), max(rates))


def format_rate(
    successes: int,
    n: int,
    confidence: float = DEFAULT_CONFIDENCE,
) -> str:
    """A rate in the shape the repo requires: `68.5% (n=200, 95% CI 61.8-74.5)`.

    Args:
        successes: Number of successes.
        n: Number of trials.
        confidence: Confidence level for the interval.

    Returns:
        The text, or `no rate (n=0)` when n is 0.
    """
    interval = wilson_interval(successes, n, confidence)
    if interval is None:
        return "no rate (n=0)"
    low, high = interval
    return (
        f"{successes / n * 100:.1f}% (n={n}, {round(confidence * 100)}% CI "
        f"{low * 100:.1f}-{high * 100:.1f})"
    )
