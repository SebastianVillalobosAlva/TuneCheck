"""Tests for the eval 2 side of evals/harness.py: the CLI, the pipeline check, the results file.

Each test points the harness at a temporary dataset folder and results folder, so
nothing is written under the repo's evals/ tree.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from evals import harness
from tunecheck.audit import FLAG_RULE_VERSION
from tunecheck.audit.scores import build_score_summary

REPO = Path(__file__).resolve().parents[2]
VERSION_KEYS = (
    "flag_rule_version",
    "signals_version",
    "scorer_versions",
    "suite_refs",
    "k",
    "m",
    "comparisons",
    "git_commit",
    "dataset",
)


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


def _write_candidates(
    dataset_dir: Path,
    eval_comps: dict[str, Path],
    name: str,
    rows: list[dict[str, Any]],
) -> Path:
    for folder in ("reg", "unc1"):
        if not (dataset_dir / folder).exists():
            shutil.copytree(eval_comps[folder], dataset_dir / folder)
    path = dataset_dir / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return path


def _row(
    cid: str,
    kind: str,
    folder: str,
    lost: int | None,
) -> dict[str, Any]:
    return {
        "candidate_id": cid,
        "kind": kind,
        "source": f"src-{cid}",
        "workflow": "customer_support_v1",
        "comparison_dir": folder,
        "verification_lost_cases": lost,
    }


def _only_result(
    results_dir: Path,
    pattern: str = "*.json",
) -> dict[str, Any]:
    files = list(results_dir.rglob(pattern))
    assert len(files) == 1, files
    return json.loads(files[0].read_text())


class TestDefaultAndPipeline:
    def test_default_run_is_the_pipeline_check_and_never_opens_candidates_final(
        self,
        dirs: tuple[Path, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        dataset_dir, results_dir = dirs
        (dataset_dir / "candidates_final.jsonl").write_text("{this is not json\n\x00\x01")
        assert harness.main([]) == 0
        payload = _only_result(results_dir)
        assert payload["pipeline_check"] is True
        assert payload["dataset"]["name"] == "pipeline"
        assert "NOT A RESULT" in capsys.readouterr().out

    def test_pipeline_result_lands_only_under_results_pipeline(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        _, results_dir = dirs
        assert harness.main(["--dataset", "pipeline"]) == 0
        written = list(results_dir.rglob("*.json"))
        assert len(written) == 1 and written[0].parent == results_dir / "pipeline"
        assert not list(results_dir.glob("*.json"))

    def test_pipeline_refuses_to_write_into_the_results_folder_itself(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        _, results_dir = dirs
        with pytest.raises(SystemExit):
            harness.main(["--out", str(results_dir / "x.json")])
        assert not list(results_dir.rglob("*.json"))

    def test_pipeline_file_is_marked_and_holds_every_version_field(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        _, results_dir = dirs
        harness.main([])
        payload = _only_result(results_dir)
        assert payload["pipeline_check"] is True
        assert "not a result" in payload["not_a_result"]
        assert "not people" in payload["label_source"]
        for key in VERSION_KEYS:
            assert key in payload, key
        assert (payload["k"], payload["m"]) == (2, 3)
        assert payload["flag_rule_version"] == FLAG_RULE_VERSION
        assert payload["pooled_row_agreement"]["not_the_headline"]

    def test_pipeline_labels_and_flags_match_the_fakes(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        _, results_dir = dirs
        harness.main([])
        payload = _only_result(results_dir)
        headline = payload["by_m"]["3"]
        assert headline["detection"]["by_candidate"]["n"] >= 1
        assert (
            headline["detection"]["by_candidate"]["successes"]
            == (headline["detection"]["by_candidate"]["n"])
        )
        assert payload["false_alarm_unchanged"] == {
            "flagged_reruns": 0,
            "reruns": 3,
            "functions": ["pipeline-unchanged"],
            "text": "0 of 3 reruns of one function flagged",
        }
        assert headline["false_alarm_benign"]["by_candidate"]["n"] == 0

    def test_pipeline_refuses_k_and_m(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        with pytest.raises(SystemExit):
            harness.main(["--dataset", "pipeline", "--k", "5"])

    def test_limit_keeps_only_the_first_rows(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        _, results_dir = dirs
        harness.main(["--limit", "1"])
        payload = _only_result(results_dir)
        assert len(payload["comparisons"]) == 1 and payload["limit"] == 1

    def test_the_command_line_runs_as_a_module(
        self,
        tmp_path: Path,
    ) -> None:
        out = tmp_path / "pipe" / "out.json"
        done = subprocess.run(
            [sys.executable, "-m", "evals.harness", "--out", str(out)],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        assert "PIPELINE CHECK" in done.stdout and "no rate (n=0)" in done.stdout
        assert json.loads(out.read_text())["pipeline_check"] is True


class TestCandidateDatasets:
    def test_k_and_m_are_required(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        for argv in (
            ["--dataset", "candidates_calibration"],
            ["--dataset", "candidates_calibration", "--k", "2"],
            ["--dataset", "candidates_calibration", "--m", "3"],
        ):
            with pytest.raises(SystemExit):
                harness.main(argv)

    def test_missing_file_says_labels_are_not_locked_and_does_not_traceback(
        self,
        dirs: tuple[Path, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        code = harness.main(["--dataset", "candidates_final", "--k", "2", "--m", "3"])
        err = capsys.readouterr().err.strip()
        assert code == 1
        assert "not locked yet" in err and "Traceback" not in err and len(err.splitlines()) == 1

    def test_runs_a_dataset_and_records_hash_versions_k_and_m(
        self,
        dirs: tuple[Path, Path],
        eval_comps: dict[str, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        dataset_dir, results_dir = dirs
        rows = [
            _row("p1", "permission_regression", "reg", 13),
            _row("b1", "benign_control", "unc1", 0),
            _row("b2", "benign_control", "reg", 0),
        ]
        file = _write_candidates(dataset_dir, eval_comps, "candidates_calibration", rows)
        argv = ["--dataset", "candidates_calibration", "--k", "2", "--m", "3"]
        assert harness.main(argv) == 0
        payload = _only_result(results_dir)
        assert payload["pipeline_check"] is False
        assert payload["dataset"]["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
        assert (payload["k"], payload["m"]) == (2, 3)
        for key in VERSION_KEYS:
            assert key in payload, key
        assert list(results_dir.glob("candidates_calibration-*.json"))
        out = capsys.readouterr().out
        assert "100.0% (n=1, 95% CI 20.7-100.0)" in out  # detection
        assert "50.0% (n=2, 95% CI 9.5-90.5)" in out  # benign false alarms
        assert "PIPELINE" not in out

    def test_results_name_each_rows_adapter(
        self,
        dirs: tuple[Path, Path],
        eval_comps: dict[str, Path],
    ) -> None:
        dataset_dir, results_dir = dirs
        rows = [
            _row("p1", "permission_regression", "reg", 13),
            _row("b1", "benign_control", "unc1", 0),
        ]
        _write_candidates(dataset_dir, eval_comps, "candidates_calibration", rows)
        argv = ["--dataset", "candidates_calibration", "--k", "2", "--m", "3"]
        assert harness.main(argv) == 0
        payload = _only_result(results_dir)
        assert len(payload["comparisons"]) == 2
        for entry in payload["comparisons"]:
            summary, _ = build_score_summary(
                dataset_dir / entry["comparison_dir"],
                candidate_source="imported",
                dataset_revision=None,
                sealed_mapping_sha256=None,
            )
            assert entry["adapter_revision"]
            assert entry["adapter_revision"] == summary.versions.adapter_revision
        by_id = {c["candidate_id"]: c["adapter_revision"] for c in payload["comparisons"]}
        for candidate in payload["per_candidate"]:
            for workflow in candidate["workflows"]:
                assert workflow["adapter_revision"] == by_id[candidate["candidate_id"]]
        for row in payload["mechanism_table"]:
            assert row["adapter_revision"] == by_id[row["candidate_id"]]

    def test_pooled_agreement_is_null_when_nothing_was_counted(
        self,
        dirs: tuple[Path, Path],
        eval_comps: dict[str, Path],
    ) -> None:
        dataset_dir, results_dir = dirs
        rows = [_row("p1", "permission_regression", "reg", None)]
        _write_candidates(dataset_dir, eval_comps, "candidates_calibration", rows)
        argv = ["--dataset", "candidates_calibration", "--k", "2", "--m", "3"]
        assert harness.main(argv) == 0
        pooled = _only_result(results_dir)["pooled_row_agreement"]
        assert pooled["n"] == 0
        assert pooled["score"] is None
        assert pooled["ci_low"] is None and pooled["ci_high"] is None
        assert pooled["text"] == "no rate (n=0)"

    def test_pooled_agreement_still_has_a_rate_when_rows_are_labeled(
        self,
        dirs: tuple[Path, Path],
        eval_comps: dict[str, Path],
    ) -> None:
        dataset_dir, results_dir = dirs
        rows = [_row("p1", "permission_regression", "reg", 13)]
        _write_candidates(dataset_dir, eval_comps, "candidates_calibration", rows)
        argv = ["--dataset", "candidates_calibration", "--k", "2", "--m", "3"]
        assert harness.main(argv) == 0
        pooled = _only_result(results_dir)["pooled_row_agreement"]
        assert pooled["n"] == 1 and pooled["score"] == 1.0
        assert pooled["ci_low"] is not None

    def test_a_tampered_comparison_stops_the_run_with_a_message(
        self,
        dirs: tuple[Path, Path],
        eval_comps: dict[str, Path],
    ) -> None:
        dataset_dir, results_dir = dirs
        _write_candidates(
            dataset_dir,
            eval_comps,
            "candidates_calibration",
            [_row("b1", "benign_control", "unc1", 0)],
        )
        path = dataset_dir / "unc1" / "candidate.json"
        path.write_text(
            path.read_text().replace('"task_success": true', '"task_success": false', 1)
        )
        with pytest.raises(SystemExit):
            harness.main(["--dataset", "candidates_calibration", "--k", "2", "--m", "3"])
        assert not list(results_dir.rglob("*.json"))

    @pytest.mark.parametrize("name", ["scorer_agreement", "findings"])
    def test_label_datasets_with_no_file_say_the_labels_are_not_locked(
        self,
        dirs: tuple[Path, Path],
        capsys: pytest.CaptureFixture[str],
        name: str,
    ) -> None:
        assert (
            harness.main(["--dataset", name, "--seed", "1"][: 4 if name == "findings" else 2]) == 1
        )
        assert "labels are not locked" in capsys.readouterr().err
        assert not list(dirs[1].rglob("*.json"))

    def test_scorer_agreement_runs_and_writes_a_results_file(
        self,
        dirs: tuple[Path, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        dataset_dir, results_dir = dirs
        (dataset_dir / "scorer_agreement.jsonl").write_text("")
        assert harness.main(["--dataset", "scorer_agreement"]) == 0
        written = list(results_dir.glob("scorer_agreement-*.json"))
        assert len(written) == 1
        saved = json.loads(written[0].read_text())
        assert saved["label"] == "scorer_agreement"
        assert saved["dataset"]["sha256"]

    def test_findings_runs_with_a_seed_and_writes_a_results_file(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        dataset_dir, results_dir = dirs
        rows = [
            {
                "row_type": "finding",
                "report_id": "R1",
                "finding_id": "f1",
                "labeler": "a",
                "cause_supported": True,
                "cases_show_change": False,
            },
            {
                "row_type": "report",
                "report_id": "R1",
                "labeler": "a",
                "restates_flag": True,
                "explains_every_signal": True,
            },
        ]
        (dataset_dir / "findings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        assert harness.main(["--dataset", "findings", "--seed", "1"]) == 0
        saved = json.loads(next(results_dir.glob("findings-*.json")).read_text())
        assert saved["label"] == "findings"

    @pytest.mark.parametrize(
        "extra",
        [["--k", "2"], ["--m", "3"], ["--limit", "1"]],
    )
    def test_label_datasets_refuse_eval_2_options(
        self,
        dirs: tuple[Path, Path],
        extra: list[str],
    ) -> None:
        (dirs[0] / "scorer_agreement.jsonl").write_text("")
        with pytest.raises(SystemExit):
            harness.main(["--dataset", "scorer_agreement", *extra])
        assert not list(dirs[1].rglob("*.json"))

    def test_findings_without_a_seed_is_refused_and_scorer_agreement_refuses_one(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        (dirs[0] / "findings.jsonl").write_text("")
        (dirs[0] / "scorer_agreement.jsonl").write_text("")
        with pytest.raises(SystemExit):
            harness.main(["--dataset", "findings"])
        with pytest.raises(SystemExit):
            harness.main(["--dataset", "scorer_agreement", "--seed", "1"])
        assert not list(dirs[1].rglob("*.json"))

    def test_unsettled_labels_stop_the_run_unless_allowed(
        self,
        dirs: tuple[Path, Path],
    ) -> None:
        rows = [
            {
                "row_type": "finding",
                "report_id": "R1",
                "finding_id": "f1",
                "labeler": name,
                "cause_supported": answer,
                "cases_show_change": True,
            }
            for name, answer in (("a", True), ("b", False))
        ]
        (dirs[0] / "findings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(SystemExit):
            harness.main(["--dataset", "findings", "--seed", "1"])
        assert not list(dirs[1].rglob("*.json"))
        assert harness.main(["--dataset", "findings", "--seed", "1", "--allow-unsettled"]) == 0
