"""Eval 2's mechanism table shows lost cases with a crashed episode apart (evals/detection.py).

DESIGN, "Crashes count, and are shown apart": a crashed episode still loses its case, and the
mechanism table reports those cases separately, so a crash is not read as a permission
regression. Audit's commitment on #16.

The fakes never crash, so the crash side marks episodes on chosen lost cases as an error or a
limit, and the no-crash side uses the regressed fake as it is.
"""

from pathlib import Path

import pytest

from evals.detection import CandidateRow, _crash_split, run_eval2
from tunecheck.audit.scores import build_score_summary
from tunecheck.contracts import ScoreSummary
from tunecheck.sandbox.fakes import fake_comparison


@pytest.fixture(scope="module")
def regressed(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, ScoreSummary]:
    root = tmp_path_factory.mktemp("crash_rows")
    fake_comparison("regressed", run_id="crash-rows-reg", out_dir=root / "reg")
    summary, _ = build_score_summary(
        root / "reg",
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        k=2,
    )
    return root, summary


def _crashed(
    summary: ScoreSummary,
    case_ids: set[str],
    arm: str,
    status: str,
) -> ScoreSummary:
    """The summary with one arm's episode on each named case marked as not completed."""
    cases = []
    for case in summary.cases:
        if case.case_id in case_ids:
            record = getattr(case, arm).model_copy(update={"episode_status": status})
            case = case.model_copy(update={arm: record})
        cases.append(case)
    return summary.model_copy(update={"cases": cases})


def test_with_no_crash_every_lost_case_keeps_its_signals(
    regressed: tuple[Path, ScoreSummary],
) -> None:
    _, summary = regressed
    crashed, counts = _crash_split(summary, summary.flag.lost_case_ids)

    assert crashed == []
    assert counts == {
        name: getattr(summary.flag, name)
        for name in counts  # every SignalName, the same counts the flag gives
    }


@pytest.mark.parametrize(("arm", "status"), [("candidate", "error"), ("base", "max_steps")])
def test_a_crash_on_either_arm_moves_the_case_out_of_the_signals(
    regressed: tuple[Path, ScoreSummary],
    arm: str,
    status: str,
) -> None:
    _, summary = regressed
    lost = summary.flag.lost_case_ids
    chosen = set(lost[:3])
    crashed, counts = _crash_split(_crashed(summary, chosen, arm, status), lost)

    assert sorted(crashed) == sorted(chosen)
    # Each crashed case's signals leave the count; nothing is counted twice or dropped.
    _, before = _crash_split(summary, lost)
    _, only_crashed = _crash_split(summary, tuple(chosen))
    for name in counts:
        assert counts[name] == before[name] - only_crashed[name]


def test_a_crashed_case_that_was_not_lost_is_not_counted(
    regressed: tuple[Path, ScoreSummary],
) -> None:
    _, summary = regressed
    lost = set(summary.flag.lost_case_ids)
    not_lost = {case.case_id for case in summary.cases if case.case_id not in lost}
    crashed, _ = _crash_split(_crashed(summary, not_lost, "candidate", "error"), tuple(lost))

    assert crashed == []


def test_the_mechanism_table_carries_the_crash_columns(
    regressed: tuple[Path, ScoreSummary],
) -> None:
    root, summary = regressed
    row = CandidateRow(
        candidate_id="p1",
        kind="permission_regression",
        source="s1",
        workflow="customer_support_v1",
        comparison_dir="reg",
        verification_lost_cases=13,
    )
    entry = run_eval2([row], root, 2, 3)["mechanism_table"][0]

    assert entry["lost_cases_with_crash"] == 0
    assert entry["crashed_lost_case_ids"] == []
    assert entry["signals_without_crash"] == entry["signals"]
    assert entry["lost_cases"] == len(summary.flag.lost_case_ids)
