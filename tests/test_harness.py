"""Tests for the eval harness statistics.

These cover the parts of evals/harness.py that are given to you, so they should
pass on a clean clone. Add your own tests for your system next to them.

    uv run pytest
"""

import json

from evals.harness import _report, _summarize, _wilson_interval, _write_results


class TestWilsonInterval:
    """Tests for the Wilson score interval."""

    def test_known_value(self):
        """137 of 200 is about 61.8 to 74.5 percent at 95 percent confidence."""
        low, high = _wilson_interval(137, 200)
        assert round(low, 3) == 0.618
        assert round(high, 3) == 0.745

    def test_zero_trials_does_not_divide_by_zero(self):
        """An empty eval set has no interval (None), never "0% to 0%"."""
        assert _wilson_interval(0, 0) is None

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
            {"correct": True, "scoring_latency_s": 1.0},
            {"correct": False, "scoring_latency_s": 2.0},
            {"correct": True, "scoring_latency_s": 3.0},
        ]
        summary = _summarize(records, 0.95)
        assert summary["n"] == 3
        assert summary["successes"] == 2
        assert round(summary["score"], 3) == 0.667

    def test_empty_records(self):
        """No examples gives no rate, no interval and no latency, not zeros."""
        summary = _summarize([], 0.95)
        assert summary["n"] == 0
        assert summary["score"] is None
        assert summary["ci_low"] is None
        assert summary["ci_high"] is None
        assert summary["scoring_latency_p50_s"] is None
        assert summary["scoring_latency_p95_s"] is None

    def test_latency_keys_say_they_time_scoring(self):
        """The summary must not offer a bare latency that reads as model speed."""
        records = [{"correct": True, "scoring_latency_s": 1.0}]
        summary = _summarize(records, 0.95)
        assert not any(k.startswith("latency") for k in summary)
        assert summary["scoring_latency_p50_s"] == 1.0
        assert summary["scoring_latency_p95_s"] == 1.0

    def test_empty_results_file_has_nulls_and_valid_json(self, tmp_path):
        """The results file for n=0 carries null, which JSON can hold."""
        path = _write_results(_summarize([], 0.95), [], "x", tmp_path / "r.json")
        summary = json.loads(path.read_text())["summary"]
        assert summary["score"] is None
        assert summary["ci_low"] is None


class TestReport:
    """Tests for the printed summary."""

    def test_empty_prints_no_rate_not_zero(self, capsys):
        _report(_summarize([], 0.95), "empty")
        out = capsys.readouterr().out
        assert "no rate (n=0)" in out
        assert "0.000" not in out
        assert "0.0%" not in out

    def test_latency_is_labelled_as_scoring_time(self, capsys):
        records = [{"correct": True, "scoring_latency_s": 0.5}]
        _report(_summarize(records, 0.95), "one")
        out = capsys.readouterr().out
        assert "scoring time (the scorer, not a model)" in out
        assert "  latency" not in out
