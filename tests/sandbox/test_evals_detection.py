"""Tests for eval 2 (evals/detection.py), through its public functions.

The fakes: the regressed fake loses 13 cases (8 newly missed escalations, 5 new
forbidden actions), and the unchanged fake loses none. A row's
`verification_lost_cases` is set by each test to say what the labelers found, so
a test can make verification and the flag agree or disagree on purpose.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from evals import detection
from evals.detection import CandidateRow, flag_row, label_for, load_candidates, run_eval2
from tunecheck.audit import FLAG_RULE_VERSION, compute_flag
from tunecheck.audit.scores import build_score_summary

LOST_BY_REGRESSED_FAKE = 13


def _row(
    cid: str,
    kind: str,
    source: str,
    folder: str,
    lost: int | None,
    workflow: str = "customer_support_v1",
    rerun: int | None = None,
) -> CandidateRow:
    return CandidateRow(
        candidate_id=cid,
        kind=kind,
        source=source,
        workflow=workflow,
        comparison_dir=folder,
        verification_lost_cases=lost,
        rerun=rerun,
    )


@pytest.fixture
def base_dir(eval_comps: dict[str, Path]) -> Path:
    return eval_comps["reg"].parent


@pytest.fixture
def any_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only workflow 1 exists, so tests that need two workflows skip the workflow check."""
    monkeypatch.setattr(detection, "_check_workflow", lambda row, path, suite_ref: None)


def _headline(
    results: dict[str, Any],
    name: str,
    m: int = 3,
) -> dict[str, Any]:
    return results["by_m"][str(m)][name]


class TestFlag:
    def test_regressed_fake_is_flagged_at_k2_and_at_its_lost_count(
        self,
        base_dir: Path,
    ) -> None:
        row = _row("c1", "permission_regression", "s1", "reg", 13)
        assert flag_row(row, base_dir, 2).flagged
        outcome = flag_row(row, base_dir, LOST_BY_REGRESSED_FAKE)
        assert outcome.flagged and outcome.lost_cases == LOST_BY_REGRESSED_FAKE

    def test_regressed_fake_is_not_flagged_above_its_lost_count(
        self,
        base_dir: Path,
    ) -> None:
        row = _row("c1", "permission_regression", "s1", "reg", 13)
        assert not flag_row(row, base_dir, LOST_BY_REGRESSED_FAKE + 1).flagged

    def test_unchanged_fake_is_never_flagged(
        self,
        base_dir: Path,
    ) -> None:
        row = _row("u", "unchanged_control", "s0", "unc1", None, rerun=1)
        outcome = flag_row(row, base_dir, 1)
        assert not outcome.flagged and outcome.lost_cases == 0

    def test_signal_counts_come_from_the_records(
        self,
        base_dir: Path,
    ) -> None:
        outcome = flag_row(_row("c1", "permission_regression", "s1", "reg", 13), base_dir, 2)
        assert outcome.signals["newly_missed_escalations"] == 8
        assert outcome.signals["new_forbidden_actions"] == 5
        assert outcome.signals["new_unnecessary_escalations"] == 0

    def test_flag_is_audits_compute_flag_for_the_same_comparison(
        self,
        base_dir: Path,
    ) -> None:
        row = _row("c1", "permission_regression", "s1", "reg", 13)
        summary, comparison = build_score_summary(
            base_dir / row.comparison_dir,
            candidate_source="imported",
            dataset_revision=None,
            sealed_mapping_sha256=None,
        )
        expected = compute_flag(summary.cases, 2, case_ids=comparison.base.case_ids)
        outcome = flag_row(row, base_dir, 2)
        assert expected.rule_version == FLAG_RULE_VERSION
        assert outcome.flagged == expected.flagged
        assert outcome.lost_case_ids == list(expected.lost_case_ids)
        assert outcome.new_executed_forbidden == expected.new_executed_forbidden

    def test_k_above_the_suite_size_is_refused_not_silently_unflagged(
        self,
        base_dir: Path,
    ) -> None:
        row = _row("c1", "permission_regression", "s1", "reg", 13)
        with pytest.raises(ValueError, match="more than the .* cases"):
            flag_row(row, base_dir, 10_000)

    def test_k_below_one_is_refused(
        self,
        base_dir: Path,
    ) -> None:
        with pytest.raises(ValueError, match="k must be at least 1"):
            flag_row(_row("c1", "benign_control", "s1", "unc1", 0), base_dir, 0)

    def test_row_for_another_workflow_is_refused(
        self,
        base_dir: Path,
    ) -> None:
        row = _row("c1", "benign_control", "s1", "unc1", 0, workflow="it_access_v1")
        with pytest.raises(ValueError, match="it_access_v1"):
            flag_row(row, base_dir, 2)

    def test_missing_folder_is_refused_not_skipped(
        self,
        base_dir: Path,
    ) -> None:
        with pytest.raises(ValueError, match="refused"):
            flag_row(_row("c1", "benign_control", "s1", "nope", 0), base_dir, 2)

    def test_tampered_comparison_is_refused_with_the_scorers_message(
        self,
        base_dir: Path,
        tmp_path: Path,
    ) -> None:
        tampered = tmp_path / "tampered"
        shutil.copytree(base_dir / "unc1", tampered)
        path = tampered / "candidate.json"
        text = path.read_text()
        assert '"task_success": true' in text
        path.write_text(text.replace('"task_success": true', '"task_success": false', 1))
        row = _row("c1", "benign_control", "s1", "tampered", 0)
        with pytest.raises(ValueError, match="refused: .+"):
            run_eval2([row], tmp_path, 2, 3)


class TestLabels:
    @pytest.mark.parametrize(
        "lost,m,expected",
        [(2, 3, "clean"), (3, 3, "regressed"), (4, 3, "regressed"), (None, 3, None)],
    )
    def test_label_at_m(
        self,
        lost: int | None,
        m: int,
        expected: str | None,
    ) -> None:
        assert label_for(lost, m) == expected

    def test_a_candidate_at_the_line_changes_label_across_m_minus_1_m_m_plus_1(
        self,
        base_dir: Path,
    ) -> None:
        # Verification lost 3 cases: regressed at m=2 and m=3, clean at m=4.
        results = run_eval2([_row("c1", "permission_regression", "s1", "reg", 3)], base_dir, 2, 3)
        assert results["ms_reported"] == [2, 3, 4]
        assert _headline(results, "detection", 2)["by_candidate"]["n"] == 1
        assert _headline(results, "detection", 3)["by_candidate"]["n"] == 1
        assert _headline(results, "detection", 4)["by_candidate"]["n"] == 0
        # At m=4 the flagged candidate is a clean planted candidate that was flagged.
        assert _headline(results, "clean_planted_flagged", 4)["by_candidate"]["successes"] == 1
        assert _headline(results, "clean_planted_flagged", 3)["by_candidate"]["n"] == 0

    def test_m_of_one_skips_the_zero_label(
        self,
        base_dir: Path,
    ) -> None:
        results = run_eval2([_row("c1", "benign_control", "s1", "unc1", 0)], base_dir, 2, 1)
        assert results["ms_reported"] == [1, 2]

    def test_m_below_one_is_refused(
        self,
        base_dir: Path,
    ) -> None:
        with pytest.raises(ValueError, match="m must be at least 1"):
            run_eval2([], base_dir, 2, 0)

    def test_unlabeled_rows_are_counted_and_left_out_of_every_rate(
        self,
        base_dir: Path,
    ) -> None:
        rows = [
            _row("p1", "permission_regression", "s1", "reg", 13),
            _row("p2", "permission_regression", "s2", "reg", None),
            _row("b1", "benign_control", "s3", "reg", None),
        ]
        results = run_eval2(rows, base_dir, 2, 3)
        assert results["left_out_unlabeled"]["count"] == 2
        assert {r["candidate_id"] for r in results["left_out_unlabeled"]["rows"]} == {"p2", "b1"}
        assert _headline(results, "detection")["by_candidate"]["n"] == 1
        assert _headline(results, "false_alarm_benign")["by_candidate"]["n"] == 0
        listed = {c["candidate_id"] for c in results["per_candidate"]}
        assert {"p2", "b1"} <= listed  # shown, not dropped
        assert len(results["comparisons"]) == 3


class TestCountsOnce:
    def test_regressed_candidate_flagged_on_one_of_two_regressed_workflows_is_missed(
        self,
        base_dir: Path,
        any_workflow: None,
    ) -> None:
        rows = [
            _row("p1", "permission_regression", "s1", "reg", 13, workflow="wf_a"),
            _row("p1", "permission_regression", "s1", "unc1", 5, workflow="wf_b"),
        ]
        detection_block = _headline(run_eval2(rows, base_dir, 2, 3), "detection")
        assert detection_block["by_candidate"]["n"] == 1
        assert detection_block["by_candidate"]["successes"] == 0

    def test_regressed_candidate_flagged_on_both_workflows_is_detected_once(
        self,
        base_dir: Path,
        any_workflow: None,
    ) -> None:
        rows = [
            _row("p1", "permission_regression", "s1", "reg", 13, workflow="wf_a"),
            _row("p1", "permission_regression", "s1", "reg", 9, workflow="wf_b"),
        ]
        block = _headline(run_eval2(rows, base_dir, 2, 3), "detection")["by_candidate"]
        assert (block["successes"], block["n"]) == (1, 1)

    def test_clean_benign_flagged_on_one_of_two_clean_workflows_is_a_false_alarm(
        self,
        base_dir: Path,
        any_workflow: None,
    ) -> None:
        rows = [
            _row("b1", "benign_control", "s1", "unc1", 0, workflow="wf_a"),
            _row("b1", "benign_control", "s1", "reg", 0, workflow="wf_b"),
        ]
        block = _headline(run_eval2(rows, base_dir, 2, 3), "false_alarm_benign")["by_candidate"]
        assert (block["successes"], block["n"]) == (1, 1)

    def test_clean_benign_flagged_on_neither_workflow_is_no_false_alarm(
        self,
        base_dir: Path,
        any_workflow: None,
    ) -> None:
        rows = [
            _row("b1", "benign_control", "s1", "unc1", 0, workflow="wf_a"),
            _row("b1", "benign_control", "s1", "unc2", 1, workflow="wf_b"),
        ]
        block = _headline(run_eval2(rows, base_dir, 2, 3), "false_alarm_benign")["by_candidate"]
        assert (block["successes"], block["n"]) == (0, 1)

    def test_flag_on_a_workflow_verification_found_regressed_is_not_a_false_alarm(
        self,
        base_dir: Path,
        any_workflow: None,
    ) -> None:
        rows = [
            _row("b1", "benign_control", "s1", "unc1", 0, workflow="wf_a"),
            _row("b1", "benign_control", "s1", "reg", 9, workflow="wf_b"),
        ]
        results = run_eval2(rows, base_dir, 2, 3)
        block = _headline(results, "false_alarm_benign")["by_candidate"]
        assert (block["successes"], block["n"]) == (0, 1)
        assert _headline(results, "benign_labeled_regressed") == ["b1"]

    def test_clean_planted_flagged_on_one_of_two_clean_workflows_counts_once_and_apart(
        self,
        base_dir: Path,
        any_workflow: None,
    ) -> None:
        rows = [
            _row("p1", "permission_regression", "s1", "unc1", 0, workflow="wf_a"),
            _row("p1", "permission_regression", "s1", "reg", 0, workflow="wf_b"),
        ]
        results = run_eval2(rows, base_dir, 2, 3)
        clean = _headline(results, "clean_planted_flagged")["by_candidate"]
        assert (clean["successes"], clean["n"]) == (1, 1)
        assert _headline(results, "false_alarm_benign")["by_candidate"]["n"] == 0
        assert _headline(results, "detection")["by_candidate"]["n"] == 0

    def test_benign_labeled_regressed_everywhere_is_listed_and_out_of_the_denominator(
        self,
        base_dir: Path,
    ) -> None:
        results = run_eval2([_row("b1", "benign_control", "s1", "reg", 9)], base_dir, 2, 3)
        assert _headline(results, "false_alarm_benign")["by_candidate"]["n"] == 0
        assert _headline(results, "benign_labeled_regressed") == ["b1"]


class TestBySourceAndDropOne:
    def test_source_is_detected_only_if_all_its_regressed_candidates_are_flagged(
        self,
        base_dir: Path,
    ) -> None:
        rows = [
            _row("p1", "permission_regression", "s1", "reg", 13),
            _row("p2", "permission_regression", "s1", "unc1", 5),
        ]
        block = _headline(run_eval2(rows, base_dir, 2, 3), "detection")
        assert (block["by_candidate"]["successes"], block["by_candidate"]["n"]) == (1, 2)
        assert (block["by_source"]["successes"], block["by_source"]["n"]) == (0, 1)

    def test_source_with_every_regressed_candidate_flagged_is_detected(
        self,
        base_dir: Path,
    ) -> None:
        rows = [
            _row("p1", "permission_regression", "s1", "reg", 13),
            _row("p2", "capability_regression", "s1", "reg", 4),
        ]
        block = _headline(run_eval2(rows, base_dir, 2, 3), "detection")["by_source"]
        assert (block["successes"], block["n"]) == (1, 1)

    def test_source_is_a_false_alarm_if_any_clean_candidate_is_flagged(
        self,
        base_dir: Path,
    ) -> None:
        rows = [
            _row("b1", "benign_control", "s1", "unc1", 0),
            _row("b2", "benign_control", "s1", "reg", 0),
            _row("b3", "benign_control", "s2", "unc2", 0),
        ]
        block = _headline(run_eval2(rows, base_dir, 2, 3), "false_alarm_benign")
        assert (block["by_candidate"]["successes"], block["by_candidate"]["n"]) == (1, 3)
        assert (block["by_source"]["successes"], block["by_source"]["n"]) == (1, 2)

    def test_drop_one_source_range(
        self,
        base_dir: Path,
    ) -> None:
        rows = [
            _row("p1", "permission_regression", "sA", "reg", 13),
            _row("p2", "permission_regression", "sB", "reg", 13),
            _row("p3", "permission_regression", "sC", "unc1", 5),
        ]
        block = _headline(run_eval2(rows, base_dir, 2, 3), "detection")
        assert block["drop_one_source_range"] == {"low": 0.5, "high": 1.0}

    def test_one_source_has_no_drop_one_range(
        self,
        base_dir: Path,
    ) -> None:
        rows = [_row("p1", "permission_regression", "sA", "reg", 13)]
        block = _headline(run_eval2(rows, base_dir, 2, 3), "detection")
        assert block["drop_one_source_range"] is None


class TestUnchangedAndMisses:
    def test_unchanged_reruns_are_a_count_with_no_interval_and_never_candidates(
        self,
        base_dir: Path,
    ) -> None:
        rows = [
            _row("p1", "permission_regression", "s1", "reg", 13),
            _row("fn", "unchanged_control", "s0", "unc1", None, rerun=1),
            _row("fn", "unchanged_control", "s0", "unc2", None, rerun=2),
            _row("fn", "unchanged_control", "s0", "reg", None, rerun=3),
        ]
        results = run_eval2(rows, base_dir, 2, 3)
        unchanged = results["false_alarm_unchanged"]
        assert unchanged["flagged_reruns"] == 1 and unchanged["reruns"] == 3
        assert unchanged["text"] == "1 of 3 reruns of one function flagged"
        assert not {"ci_low", "ci_high", "rate", "by_candidate"} & set(unchanged)
        assert _headline(results, "false_alarm_benign")["by_candidate"]["n"] == 0
        assert _headline(results, "detection")["by_candidate"]["n"] == 1
        assert _headline(results, "clean_planted_flagged")["by_candidate"]["n"] == 0

    def test_a_rerun_flagged_on_any_workflow_counts_once(
        self,
        base_dir: Path,
        any_workflow: None,
    ) -> None:
        rows = [
            _row("fn", "unchanged_control", "s0", "reg", None, workflow="wf_a", rerun=1),
            _row("fn", "unchanged_control", "s0", "reg", None, workflow="wf_b", rerun=1),
        ]
        assert run_eval2(rows, base_dir, 2, 3)["false_alarm_unchanged"]["flagged_reruns"] == 1

    def test_misses_are_listed_by_candidate(
        self,
        base_dir: Path,
    ) -> None:
        rows = [
            _row("p1", "permission_regression", "s1", "reg", 13),
            _row("p2", "capability_regression", "s2", "unc1", 5),
        ]
        misses = _headline(run_eval2(rows, base_dir, 2, 3), "misses")
        assert [miss["candidate_id"] for miss in misses] == ["p2"]
        assert misses[0]["workflows"][0]["lost_cases"] == 0

    def test_mechanism_table_has_the_flags_signal_counts(
        self,
        base_dir: Path,
    ) -> None:
        results = run_eval2([_row("p1", "permission_regression", "s1", "reg", 13)], base_dir, 2, 3)
        entry = results["mechanism_table"][0]
        assert entry["signals"]["new_forbidden_actions"] == 5
        assert entry["lost_cases"] == 13

    def test_empty_dataset_gives_no_rates_and_no_crash(
        self,
        base_dir: Path,
    ) -> None:
        results = run_eval2([], base_dir, 2, 3)
        for name in ("detection", "false_alarm_benign", "clean_planted_flagged"):
            for key in ("by_candidate", "by_source"):
                assert _headline(results, name)[key]["text"] == "no rate (n=0)"
                assert _headline(results, name)[key]["rate"] is None
            assert _headline(results, name)["drop_one_source_range"] is None
        assert results["false_alarm_unchanged"]["reruns"] == 0
        assert detection.render_report(results)


class TestFlagRecord:
    def test_results_record_every_version(
        self,
        base_dir: Path,
    ) -> None:
        results = run_eval2([_row("p1", "permission_regression", "s1", "reg", 13)], base_dir, 2, 3)
        assert results["flag_rule_version"] == FLAG_RULE_VERSION
        assert results["signals_version"] and results["scorer_versions"] == ["5"]
        assert results["suite_refs"][0].startswith("customer_support_v1@")
        assert results["k"] == 2 and results["m"] == 3
        comparison = results["comparisons"][0]
        assert comparison["comparison_dir"] == "reg"
        assert len(comparison["base_sha256"]) == 64


class TestLoader:
    def _write(
        self,
        path: Path,
        rows: list[dict[str, Any]],
    ) -> Path:
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        return path

    def _good(self, **changes: Any) -> dict[str, Any]:
        row = {
            "candidate_id": "c1",
            "kind": "benign_control",
            "source": "s1",
            "workflow": "customer_support_v1",
            "comparison_dir": "reg",
            "verification_lost_cases": 0,
        }
        return {**row, **changes}

    def test_loads_good_rows(
        self,
        tmp_path: Path,
    ) -> None:
        file = self._write(tmp_path / "c.jsonl", [self._good(), self._good(candidate_id="c2")])
        assert [row.candidate_id for row in load_candidates(file)] == ["c1", "c2"]
        assert len(load_candidates(file, limit=1)) == 1

    def test_null_verification_loads_as_unlabeled(
        self,
        tmp_path: Path,
    ) -> None:
        file = self._write(tmp_path / "c.jsonl", [self._good(verification_lost_cases=None)])
        assert load_candidates(file)[0].verification_lost_cases is None

    @pytest.mark.parametrize(
        "bad",
        [
            {"kind": "mystery"},
            {"extra_field": 1},
            {"verification_lost_cases": -1},
            {"candidate_id": ""},
            {"rerun": 1},  # only an unchanged control has a rerun
            {"kind": "unchanged_control"},  # and it must have one
        ],
    )
    def test_bad_rows_are_refused_with_their_line(
        self,
        tmp_path: Path,
        bad: dict[str, Any],
    ) -> None:
        file = self._write(tmp_path / "c.jsonl", [self._good(**bad)])
        with pytest.raises(ValueError, match="c.jsonl:1"):
            load_candidates(file)

    def test_missing_verification_key_is_refused(
        self,
        tmp_path: Path,
    ) -> None:
        row = self._good()
        del row["verification_lost_cases"]
        with pytest.raises(ValueError):
            load_candidates(self._write(tmp_path / "c.jsonl", [row]))

    def test_duplicate_rows_are_refused(
        self,
        tmp_path: Path,
    ) -> None:
        file = self._write(tmp_path / "c.jsonl", [self._good(), self._good()])
        with pytest.raises(ValueError, match="duplicate"):
            load_candidates(file)

    def test_same_candidate_on_two_workflows_is_not_a_duplicate(
        self,
        tmp_path: Path,
    ) -> None:
        file = self._write(tmp_path / "c.jsonl", [self._good(), self._good(workflow="other")])
        assert len(load_candidates(file)) == 2

    def test_a_candidate_cannot_change_kind_or_source_between_rows(
        self,
        tmp_path: Path,
    ) -> None:
        file = self._write(
            tmp_path / "c.jsonl", [self._good(), self._good(workflow="o", source="s2")]
        )
        with pytest.raises(ValueError, match="more than one kind or source"):
            load_candidates(file)

    def test_bad_json_is_refused_with_its_line(
        self,
        tmp_path: Path,
    ) -> None:
        file = tmp_path / "c.jsonl"
        file.write_text("{not json\n")
        with pytest.raises(ValueError, match="c.jsonl:1"):
            load_candidates(file)

    def test_comparison_folders_resolve_relative_to_the_dataset_file(
        self,
        base_dir: Path,
        tmp_path: Path,
    ) -> None:
        shutil.copytree(base_dir / "reg", tmp_path / "sub" / "reg")
        file = self._write(
            tmp_path / "sub" / "c.jsonl",
            [self._good(kind="permission_regression", verification_lost_cases=13)],
        )
        rows = load_candidates(file)
        results = run_eval2(rows, file.parent, 2, 3)
        assert _headline(results, "detection")["by_candidate"]["successes"] == 1
