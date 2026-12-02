"""Tests for `evals.harness --rows`: eval 2 on a pilot's rows file, outside evals/dataset."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from evals import harness
from tunecheck.sandbox.fakes import fake_comparison


@pytest.fixture
def dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[Path, Path]:
    """A temporary dataset folder and results folder, patched into the harness."""
    dataset_dir, results_dir = tmp_path / "dataset", tmp_path / "results"
    dataset_dir.mkdir()
    monkeypatch.setattr(harness, "DATASET_DIR", dataset_dir)
    monkeypatch.setattr(harness, "RESULTS_DIR", results_dir)
    return dataset_dir, results_dir


def _row(
    folder: str,
    rerun: int,
) -> dict[str, Any]:
    return {
        "candidate_id": "unchanged",
        "kind": "unchanged_control",
        "source": "none",
        "workflow": "customer_support_v1",
        "comparison_dir": folder,
        "verification_lost_cases": None,
        "rerun": rerun,
    }


def _pilot(
    folder: Path,
    rows: list[dict[str, Any]] | None = None,
) -> Path:
    """A pilot folder with two unchanged-fake comparisons and a rows file pointing at them."""
    folder.mkdir(parents=True)
    for rerun in (1, 2):
        fake_comparison("unchanged", run_id=f"rows-unc{rerun}", out_dir=folder / f"unc{rerun}")
    rows = rows if rows is not None else [_row("unc1", 1), _row("unc2", 2)]
    path = folder / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return path


def test_rows_run_writes_beside_the_rows_file_under_its_own_name(
    dirs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_dir, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test")
    assert harness.main(["--rows", str(rows), "--k", "2", "--m", "3"]) == 0
    written = list(rows.parent.glob("eval2-*.json"))
    assert len(written) == 1
    payload = json.loads(written[0].read_text())
    assert payload["dataset"] == {
        "name": "rows",
        "path": str(rows),
        "sha256": hashlib.sha256(rows.read_bytes()).hexdigest(),
    }
    assert payload["pipeline_check"] is False
    assert (payload["k"], payload["m"]) == (2, 3)
    assert payload["false_alarm_unchanged"]["reruns"] == 2
    # Nothing under the calibration or final names, and nothing in the score history root.
    assert not list(dataset_dir.iterdir())
    assert not [p for p in results_dir.iterdir() if p.is_file()]
    assert "unchanged control: 0 of 2 reruns" in capsys.readouterr().out


def test_out_overrides_the_place_beside_the_rows_file(
    dirs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    _, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test")
    out = tmp_path / "elsewhere" / "results.json"
    argv = ["--rows", str(rows), "--k", "2", "--m", "3", "--out", str(out)]
    assert harness.main(argv) == 0
    assert json.loads(out.read_text())["dataset"]["name"] == "rows"
    assert not list(rows.parent.glob("eval2-*.json"))


def test_refuses_a_rows_file_inside_evals_dataset(
    dirs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_dir, _ = dirs
    rows = _pilot(dataset_dir / "pilot")
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(rows), "--k", "2", "--m", "3"])
    assert exc.value.code == 1
    assert "run those files with --dataset" in capsys.readouterr().err
    assert not list(rows.parent.glob("eval2-*.json"))


@pytest.mark.parametrize(
    "extra",
    [
        ["--dataset", "candidates_calibration", "--k", "2", "--m", "3"],
        ["--dataset", "pipeline"],
        ["--k", "2"],
        ["--m", "3"],
        [],
    ],
)
def test_refuses_rows_with_a_dataset_or_without_k_and_m(
    dirs: tuple[Path, Path],
    extra: list[str],
) -> None:
    _, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test")
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(rows), *extra])
    assert exc.value.code == 2
    assert not list(rows.parent.glob("eval2-*.json"))


def test_a_missing_rows_file_exits_with_a_message(
    dirs: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "nope" / "rows.jsonl"
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(missing), "--k", "2", "--m", "3"])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert str(missing) in err and "labels are not locked" not in err


def test_a_bad_row_is_refused_with_its_line(
    dirs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, results_dir = dirs
    bad = [_row("unc1", 1), {**_row("unc2", 2), "rerun": None}]
    rows = _pilot(results_dir / "eval2-pilot-test", rows=bad)
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(rows), "--k", "2", "--m", "3"])
    assert exc.value.code == 1
    assert "rows.jsonl:2" in capsys.readouterr().err


def test_a_comparison_folder_that_does_not_exist_is_refused(
    dirs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test", rows=[_row("no-such-run", 1)])
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(rows), "--k", "2", "--m", "3"])
    assert exc.value.code == 1
    assert "no-such-run" in capsys.readouterr().err


def test_dataset_runs_are_unchanged_by_the_new_option(
    dirs: tuple[Path, Path],
) -> None:
    """The default is still the pipeline check, and --dataset still reads evals/dataset."""
    _, results_dir = dirs
    assert harness.main([]) == 0
    assert list((results_dir / "pipeline").glob("*.json"))
