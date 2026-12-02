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
    """A temporary repo with its dataset and results folders, patched into the harness."""
    dataset_dir, results_dir = tmp_path / "evals" / "dataset", tmp_path / "evals" / "results"
    dataset_dir.mkdir(parents=True)
    monkeypatch.setattr(harness, "DATASET_DIR", dataset_dir)
    monkeypatch.setattr(harness, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(harness, "REPO_ROOT", tmp_path.resolve())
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
    written = list(rows.parent.glob("rows-*.json"))
    assert len(written) == 1
    payload = json.loads(written[0].read_text())
    assert payload["dataset"] == {
        "name": "rows",
        "path": "evals/results/eval2-pilot-test/rows.jsonl",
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
    out = results_dir / "elsewhere" / "results.json"
    argv = ["--rows", str(rows), "--k", "2", "--m", "3", "--out", str(out)]
    assert harness.main(argv) == 0
    assert json.loads(out.read_text())["dataset"]["name"] == "rows"
    assert not list(rows.parent.glob("rows-*.json"))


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
    assert not list(rows.parent.glob("rows-*.json"))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--dataset", "candidates_calibration", "--k", "2", "--m", "3"], "not allowed with"),
        (["--dataset", "pipeline", "--k", "2", "--m", "3"], "not allowed with"),
        (["--k", "2"], "--k and --m are required"),
        (["--m", "3"], "--k and --m are required"),
        ([], "--k and --m are required"),
        (["--k", "2", "--m", "3", "--seed", "1"], "apply to eval 1 and 3"),
        (["--k", "2", "--m", "3", "--allow-unsettled"], "apply to eval 1 and 3"),
    ],
)
def test_refuses_rows_with_a_dataset_a_label_option_or_without_k_and_m(
    dirs: tuple[Path, Path],
    extra: list[str],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test")
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(rows), *extra])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not list(rows.parent.glob("rows-*.json"))


def test_a_different_letter_case_of_evals_dataset_is_still_refused(
    dirs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_dir, _ = dirs
    rows = _pilot(dataset_dir / "pilot")
    if not Path(str(tmp_path / "EVALS")).exists():
        pytest.skip("this disk tells letter cases apart")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", "EVALS/DATASET/pilot/rows.jsonl", "--k", "2", "--m", "3"])
    assert exc.value.code == 1
    assert not list(rows.parent.glob("rows-*.json"))


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda root: root / "nope" / "rows.jsonl", "does not exist"),
        (lambda root: root, "is not a file"),
    ],
)
def test_a_missing_rows_file_or_a_folder_exits_with_its_own_message(
    dirs: tuple[Path, Path],
    make: Any,
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, results_dir = dirs
    results_dir.mkdir()
    target = make(results_dir)
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(target), "--k", "2", "--m", "3"])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert message in err and "labels are not locked" not in err


def test_refuses_a_rows_file_outside_the_repo(
    dirs: tuple[Path, Path],
    tmp_path_factory: pytest.TempPathFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = _pilot(tmp_path_factory.mktemp("outside") / "pilot")
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(rows), "--k", "2", "--m", "3"])
    assert exc.value.code == 1
    assert "outside the repo" in capsys.readouterr().err
    assert not list(rows.parent.glob("rows-*.json"))


def test_a_rows_file_in_the_results_root_cannot_write_into_the_score_history(
    dirs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test")
    root_rows = results_dir / "rows.jsonl"
    root_rows.write_text(
        rows.read_text().replace('"comparison_dir": "', '"comparison_dir": "eval2-pilot-test/')
    )
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(root_rows), "--k", "2", "--m", "3"])
    assert exc.value.code == 1
    assert "out of the score history" in capsys.readouterr().err
    assert not [p for p in results_dir.iterdir() if p.suffix == ".json"]


def test_out_into_the_results_root_is_refused(
    dirs: tuple[Path, Path],
) -> None:
    _, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test")
    out = results_dir / "pilot.json"
    with pytest.raises(SystemExit) as exc:
        harness.main(["--rows", str(rows), "--k", "2", "--m", "3", "--out", str(out)])
    assert exc.value.code == 1
    assert not out.exists()


def test_a_relative_path_from_another_folder_records_the_same_repo_path(
    dirs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test")
    monkeypatch.chdir(tmp_path / "evals")
    argv = ["--rows", "results/eval2-pilot-test/rows.jsonl", "--k", "2", "--m", "3"]
    assert harness.main(argv) == 0
    payload = json.loads(next(rows.parent.glob("rows-*.json")).read_text())
    assert payload["dataset"]["path"] == "evals/results/eval2-pilot-test/rows.jsonl"


def test_the_dataset_check_holds_from_another_folder_and_through_a_link(
    dirs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_dir, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test")
    (dataset_dir / "link.jsonl").symlink_to(rows)
    monkeypatch.chdir(tmp_path / "evals")
    for given in ("dataset/link.jsonl", str(dataset_dir / "link.jsonl")):
        with pytest.raises(SystemExit) as exc:
            harness.main(["--rows", given, "--k", "2", "--m", "3"])
        assert exc.value.code == 1
    assert not list(rows.parent.glob("rows-*.json"))


@pytest.mark.parametrize(
    ("dataset", "with_rows"),
    [("rows", False), ("candidates_calibration", True), ("pipeline", True)],
)
def test_run_dataset_refuses_rows_path_without_dataset_rows(
    dirs: tuple[Path, Path],
    dataset: str,
    with_rows: bool,
) -> None:
    _, results_dir = dirs
    rows = _pilot(results_dir / "eval2-pilot-test")
    with pytest.raises(ValueError, match="rows_path goes with dataset"):
        harness.run_dataset(dataset, 2, 3, None, 0.95, None, rows if with_rows else None)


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
    dataset_dir, results_dir = dirs
    assert harness.main([]) == 0
    assert list((results_dir / "pipeline").glob("*.json"))
    rows = _pilot(dataset_dir / "x")
    (dataset_dir / "candidates_calibration.jsonl").write_text(
        rows.read_text().replace('"comparison_dir": "', '"comparison_dir": "x/')
    )
    argv = ["--dataset", "candidates_calibration", "--k", "2", "--m", "3"]
    assert harness.main(argv) == 0
    payload = json.loads(next(results_dir.glob("candidates_calibration-*.json")).read_text())
    assert payload["dataset"]["name"] == "candidates_calibration"
    assert payload["dataset"]["path"] == str(dataset_dir / "candidates_calibration.jsonl")
