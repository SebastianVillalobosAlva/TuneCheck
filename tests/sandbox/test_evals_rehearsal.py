"""The eval 1 rehearsal (evals/rehearse_eval1.py): scripted episodes, FAKE labels, whole path.

If this fails, the path from episodes to final numbers has a bug, or the rehearsal's own
checks (an independent recount of the confusion tables, the bad-input refusals) caught one.
"""

from pathlib import Path

import pytest

from evals import rehearse_eval1 as rh


def test_rehearsal_runs_the_whole_path(tmp_path: Path) -> None:
    summary = rh.rehearse(tmp_path / "run", seed=1)
    assert summary["split_episodes"] > 0 and summary["settled_rows"] == summary["split_episodes"]
    assert (tmp_path / "run" / rh.BANNER_FILE).exists()
    assert "Scorer agreement (eval 1)" in summary["report"]
    assert summary["scorer_summary"]["n"] == 54 and summary["baseline_summary"]["n"] == 54


def test_rehearsal_lists_unsettled_episodes_and_refuses_them_by_default(tmp_path: Path) -> None:
    summary = rh.rehearse(tmp_path / "run", seed=3, leave_unsettled=2)
    assert summary["settled_rows"] == summary["split_episodes"] - 2


def test_rehearsal_refuses_a_folder_inside_the_repo() -> None:
    with pytest.raises(rh.RehearsalError, match="inside the repo"):
        rh.rehearse(rh.REPO / "evals" / "labeling" / "rehearsal-should-not-exist")
    assert not (rh.REPO / "evals" / "labeling" / "rehearsal-should-not-exist").exists()


def test_rehearsal_never_writes_the_repos_label_file(tmp_path: Path) -> None:
    labels = rh.REPO / "evals" / "dataset" / "scorer_agreement.jsonl"
    existed = labels.exists()
    rh.rehearse(tmp_path / "run", seed=2, slip=0.0)
    assert labels.exists() == existed
