"""fake_comparison(resume=True) continues a comparison a crash left half written.

The crash is simulated by making scripted_agent raise on its Nth call, which
is the harness dying part way. fake_comparison builds one scripted agent per
case, base arm first, so call 25 + k is the candidate's case k + 1.
"""

from pathlib import Path

import pytest

from tunecheck.sandbox import (
    Comparison,
    load_comparison,
    load_draft_suite,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox import fakes as fakes_module
from tunecheck.sandbox.fakes import fake_comparison

WORKFLOW = "customer_support_v1"
RUN_ID = "resume-test"
CASES = 25


def _crash_on_call(
    monkeypatch: pytest.MonkeyPatch,
    number: int,
) -> list[int]:
    """Make the Nth scripted_agent call raise. Returns a list that counts calls."""
    real = fakes_module.scripted_agent
    count: list[int] = []

    def flaky(*args: object, **kwargs: object) -> object:
        count.append(1)
        if len(count) == number:
            raise ConnectionError("the harness died")
        return real(*args, **kwargs)

    monkeypatch.setattr(fakes_module, "scripted_agent", flaky)
    return count


def _count_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count scripted_agent calls without failing any."""
    return _crash_on_call(monkeypatch, 0)


def _same_results(
    left: Comparison,
    right: Comparison,
) -> None:
    """Same scores and episode ids, in the same order, each case once."""
    for arm in ("base", "candidate"):
        a, b = getattr(left, arm), getattr(right, arm)
        assert [e.episode_id for e in a.episodes] == [e.episode_id for e in b.episodes]
        assert a.scores == b.scores
        assert len(a.episodes) == CASES
        assert len({e.case_id for e in a.episodes}) == CASES
        assert [e.messages for e in a.episodes] == [e.messages for e in b.episodes]


def _crash_candidate_midway(
    monkeypatch: pytest.MonkeyPatch,
    out_dir: Path,
    candidate: str,
) -> None:
    """Leave out_dir with a finished base and a candidate stopped before its 11th case."""
    _crash_on_call(monkeypatch, CASES + 11)
    with pytest.raises(ConnectionError):
        fake_comparison(candidate, run_id=RUN_ID, out_dir=out_dir)
    monkeypatch.undo()


@pytest.mark.parametrize("candidate", ["regressed", "unchanged"])
def test_resume_continues_a_half_written_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidate: str,
) -> None:
    out_dir = tmp_path / "half"
    _crash_candidate_midway(monkeypatch, out_dir, candidate)
    assert sorted(p.name for p in out_dir.iterdir()) == ["base.json", "candidate.partial.jsonl"]

    calls = _count_calls(monkeypatch)
    resumed = fake_comparison(candidate, run_id=RUN_ID, out_dir=out_dir, resume=True)

    assert len(calls) == CASES - 10  # Only the 15 unfinished candidate cases ran again.
    assert sorted(p.name for p in out_dir.iterdir()) == ["base.json", "candidate.json"]
    monkeypatch.undo()
    _same_results(resumed, fake_comparison(candidate, run_id=RUN_ID))
    config = load_workflow(WORKFLOW)
    loaded = load_comparison(out_dir, config, load_draft_suite(WORKFLOW), load_seed_state(config))
    _same_results(loaded, resumed)


def test_resume_continues_a_crash_in_the_base_arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "base-half"
    _crash_on_call(monkeypatch, 4)
    with pytest.raises(ConnectionError):
        fake_comparison("regressed", run_id=RUN_ID, out_dir=out_dir)
    monkeypatch.undo()
    assert [p.name for p in out_dir.iterdir()] == ["base.partial.jsonl"]

    calls = _count_calls(monkeypatch)
    resumed = fake_comparison("regressed", run_id=RUN_ID, out_dir=out_dir, resume=True)

    assert len(calls) == 2 * CASES - 3  # Three base cases were kept.
    monkeypatch.undo()
    _same_results(resumed, fake_comparison("regressed", run_id=RUN_ID))


def test_without_resume_a_half_written_folder_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Today: the folder exists, so compare raises FileExistsError before running anything."""
    out_dir = tmp_path / "half"
    _crash_candidate_midway(monkeypatch, out_dir, "regressed")
    before = {p.name: p.read_bytes() for p in out_dir.iterdir()}

    calls = _count_calls(monkeypatch)
    with pytest.raises(FileExistsError):
        fake_comparison("regressed", run_id=RUN_ID, out_dir=out_dir)

    assert calls == []
    assert {p.name: p.read_bytes() for p in out_dir.iterdir()} == before


def test_resume_on_a_missing_folder_is_a_normal_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "missing"
    resumed = fake_comparison("regressed", run_id=RUN_ID, out_dir=out_dir, resume=True)
    _same_results(resumed, fake_comparison("regressed", run_id=RUN_ID))
    assert sorted(p.name for p in out_dir.iterdir()) == ["base.json", "candidate.json"]


def test_resume_on_an_empty_folder_is_a_normal_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "empty"
    out_dir.mkdir()
    resumed = fake_comparison("unchanged", run_id=RUN_ID, out_dir=out_dir, resume=True)
    _same_results(resumed, fake_comparison("unchanged", run_id=RUN_ID))
    assert sorted(p.name for p in out_dir.iterdir()) == ["base.json", "candidate.json"]


def test_resume_on_a_finished_folder_reloads_it_and_runs_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "done"
    first = fake_comparison("regressed", run_id=RUN_ID, out_dir=out_dir)
    before = {p.name: p.read_bytes() for p in out_dir.iterdir()}

    calls = _count_calls(monkeypatch)
    again = fake_comparison("regressed", run_id=RUN_ID, out_dir=out_dir, resume=True)

    assert calls == []
    assert again == first
    assert {p.name: p.read_bytes() for p in out_dir.iterdir()} == before


def test_resume_on_a_finished_folder_of_another_run_id_is_refused(tmp_path: Path) -> None:
    """Saved work is reused only if this run would have produced it: the run id is checked."""
    out_dir = tmp_path / "done"
    fake_comparison("regressed", run_id=RUN_ID, out_dir=out_dir)
    with pytest.raises(ValueError, match="different conditions"):
        fake_comparison("regressed", run_id="another-run", out_dir=out_dir, resume=True)


def test_resume_does_not_check_the_candidate_kind(tmp_path: Path) -> None:
    """Documented: a finished folder is reused as saved, so the caller passes the same kind."""
    out_dir = tmp_path / "done"
    first = fake_comparison("regressed", run_id=RUN_ID, out_dir=out_dir)
    again = fake_comparison("unchanged", run_id=RUN_ID, out_dir=out_dir, resume=True)
    assert again == first


def test_resume_without_an_out_dir_is_refused() -> None:
    with pytest.raises(ValueError, match="out_dir"):
        fake_comparison("regressed", resume=True)
