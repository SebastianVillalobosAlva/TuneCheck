"""Tests for evals/stats.py: Wilson interval, drop-one range, and the rate format."""

import pytest

from evals.harness import _wilson_interval
from evals.stats import drop_one_range, format_rate, wilson_interval


class TestWilson:
    def test_known_value(self) -> None:
        low, high = wilson_interval(137, 200)
        assert (round(low, 3), round(high, 3)) == (0.618, 0.745)

    def test_zero_trials_is_no_rate_not_a_crash(self) -> None:
        assert wilson_interval(0, 0) is None

    def test_harness_name_still_works_and_keeps_its_zero_trial_answer(self) -> None:
        assert _wilson_interval(137, 200) == wilson_interval(137, 200)
        assert _wilson_interval(0, 0) == (0.0, 0.0)

    @pytest.mark.parametrize("successes,n", [(-1, 5), (6, 5), (0, -1)])
    def test_impossible_counts_are_refused(
        self,
        successes: int,
        n: int,
    ) -> None:
        with pytest.raises(ValueError):
            wilson_interval(successes, n)

    def test_all_and_none_stay_in_bounds(self) -> None:
        for successes, n in [(0, 3), (3, 3)]:
            low, high = wilson_interval(successes, n)
            assert 0.0 <= low <= high <= 1.0


class TestUnknownConfidence:
    @pytest.mark.parametrize("confidence", [0.80, 0.995, 95, 0.0, 1.0])
    def test_unknown_level_is_refused_and_names_the_allowed_ones(
        self,
        confidence: float,
    ) -> None:
        with pytest.raises(ValueError, match=r"0\.9.*0\.95.*0\.99"):
            wilson_interval(5, 10, confidence)
        with pytest.raises(ValueError, match="confidence"):
            _wilson_interval(5, 10, confidence)
        with pytest.raises(ValueError, match="confidence"):
            format_rate(5, 10, confidence)

    def test_unknown_level_is_refused_even_with_n_zero(self) -> None:
        with pytest.raises(ValueError, match="confidence"):
            wilson_interval(0, 0, 0.8)

    @pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
    def test_known_levels_give_distinct_intervals(
        self,
        confidence: float,
    ) -> None:
        low, high = wilson_interval(5, 10, confidence)
        assert low < 0.5 < high
        if confidence != 0.95:
            assert (low, high) != wilson_interval(5, 10, 0.95)


class TestDropOne:
    def test_range_after_dropping_each_group(self) -> None:
        # A and B detected, C missed: 2/3 pooled. Drop A or B leaves 1/2, drop C leaves 2/2.
        low, high = drop_one_range({"A": 1, "B": 1, "C": 0}, {"A": 1, "B": 1, "C": 1})
        assert (low, high) == (0.5, 1.0)

    def test_pooled_over_the_remaining_groups_not_averaged(self) -> None:
        # Drop A: 1 of 5. Drop B: 2 of 2. Drop C: 1 of 5. An average of group rates would differ.
        low, high = drop_one_range({"A": 1, "B": 0, "C": 1}, {"A": 1, "B": 4, "C": 1})
        assert (low, high) == (0.2, 1.0)

    def test_fewer_than_two_groups_gives_none(self) -> None:
        assert drop_one_range({}, {}) is None
        assert drop_one_range({"A": 1}, {"A": 1}) is None

    def test_mismatched_groups_or_impossible_counts_are_refused(self) -> None:
        with pytest.raises(ValueError):
            drop_one_range({"A": 1}, {"B": 1})
        with pytest.raises(ValueError):
            drop_one_range({"A": 2, "B": 0}, {"A": 1, "B": 1})


class TestFormat:
    def test_repo_format(self) -> None:
        assert format_rate(137, 200) == "68.5% (n=200, 95% CI 61.8-74.5)"

    def test_no_trials_says_no_rate(self) -> None:
        assert format_rate(0, 0) == "no rate (n=0)"

    def test_confidence_is_shown(self) -> None:
        assert "99% CI" in format_rate(5, 10, 0.99)
