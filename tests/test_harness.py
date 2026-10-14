"""Tests for the eval harness statistics.

These cover the parts of evals/harness.py that are given to you, so they should
pass on a clean clone. Add your own tests for your system next to them.

    uv run pytest
"""

from evals.harness import _summarize, _wilson_interval


class TestWilsonInterval:
    """Tests for the Wilson score interval."""

    def test_known_value(self):
        """137 of 200 is about 61.8 to 74.5 percent at 95 percent confidence."""
        low, high = _wilson_interval(137, 200)
        assert round(low, 3) == 0.618
        assert round(high, 3) == 0.745

    def test_zero_trials_does_not_divide_by_zero(self):
        """An empty eval set returns zeros rather than raising."""
        assert _wilson_interval(0, 0) == (0.0, 0.0)

    def test_interval_stays_in_bounds_at_the_extremes(self):
        """All successes or none still gives a proportion inside [0, 1]."""
        for successes, n in [(0, 10), (10, 10), (1, 1)]:
            low, high = _wilson_interval(successes, n)
            assert 0.0 <= low <= high <= 1.0

    def test_small_n_gives_a_wide_interval(self):
        """The point of reporting n: 4 of 5 says much less than 160 of 200."""
        small_low, small_high = _wilson_interval(4, 5)
        big_low, big_high = _wilson_interval(160, 200)
        assert (small_high - small_low) > (big_high - big_low)


class TestSummarize:
    """Tests for the per-run summary."""

    def test_counts_and_score(self):
        """Score is successes over n."""
        records = [
            {"correct": True, "latency_s": 1.0},
            {"correct": False, "latency_s": 2.0},
            {"correct": True, "latency_s": 3.0},
        ]
        summary = _summarize(records, 0.95)
        assert summary["n"] == 3
        assert summary["successes"] == 2
        assert round(summary["score"], 3) == 0.667

    def test_empty_records(self):
        """No examples summarizes to zeros rather than raising."""
        summary = _summarize([], 0.95)
        assert summary["n"] == 0
        assert summary["score"] == 0.0
