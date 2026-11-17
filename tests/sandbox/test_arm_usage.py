"""An arm's token and time totals, for cost and latency reports (asked for on #64)."""

import pytest

from tunecheck.sandbox.fakes import fake_comparison


def _with(run, index, **changes):
    episodes = list(run.episodes)
    episodes[index] = episodes[index].model_copy(update=changes)
    return run.model_copy(update={"episodes": episodes})


def _counted(run):
    episodes = [
        e.model_copy(update={"input_tokens": 10 + i, "output_tokens": 2, "elapsed_s": 0.5})
        for i, e in enumerate(run.episodes)
    ]
    return run.model_copy(update={"episodes": episodes})


def test_totals_sum_every_episode():
    run = _counted(fake_comparison("regressed").candidate)
    n = len(run.episodes)
    assert run.input_tokens == sum(10 + i for i in range(n))
    assert run.output_tokens == 2 * n
    assert run.episode_seconds == pytest.approx(0.5 * n)


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
def test_one_episode_without_a_count_makes_the_total_unknown_not_smaller(field):
    run = _with(_counted(fake_comparison("unchanged").base), 3, **{field: None})
    assert getattr(run, field) is None
    other = "output_tokens" if field == "input_tokens" else "input_tokens"
    assert getattr(run, other) is not None


def test_a_real_zero_is_zero_not_unknown():
    run = _counted(fake_comparison("unchanged").base)
    episodes = [e.model_copy(update={"input_tokens": 0}) for e in run.episodes]
    assert run.model_copy(update={"episodes": episodes}).input_tokens == 0


def test_the_scripted_fake_reports_no_tokens_so_its_total_is_unknown():
    run = fake_comparison("unchanged").base
    assert {e.input_tokens for e in run.episodes} == {None}
    assert run.input_tokens is None and run.output_tokens is None
    assert run.episode_seconds >= 0
