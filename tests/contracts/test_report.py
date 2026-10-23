"""Report: valid reports build; findings without real evidence or versions are rejected."""

from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import AuditorFindings, Report


def _finding(report_data: dict[str, Any]) -> dict[str, Any]:
    return report_data["audit"]["findings"][0]


def test_report_builds(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    assert report.audit.findings[0].episode_ids == ("ep-0007-base", "ep-0007-cand")
    assert report.scores.metrics[1].delta == 3
    assert report.scores.metrics[1].candidate_is_worse


def test_report_survives_a_json_round_trip(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    assert Report.model_validate_json(report.model_dump_json()) == report


# Versions


def test_report_without_versions_is_rejected(report_data: dict[str, Any]) -> None:
    del report_data["scores"]["versions"]
    with pytest.raises(ValidationError, match="versions"):
        Report.model_validate(report_data)


def test_empty_dataset_revision_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["versions"]["dataset_revision"] = "  "
    with pytest.raises(ValidationError, match="dataset_revision"):
        Report.model_validate(report_data)


def test_several_seeds_are_allowed(report_data: dict[str, Any]) -> None:
    report_data["scores"]["versions"]["seeds"] = [0, 1, 2]
    assert Report.model_validate(report_data).scores.versions.seeds == (0, 1, 2)


def test_no_seeds_means_greedy(report_data: dict[str, Any]) -> None:
    assert Report.model_validate(report_data).scores.versions.seeds == ()


# The auditor cannot hold or change scores (hard rule 4)


def test_auditor_output_has_no_score_fields() -> None:
    assert set(AuditorFindings.model_fields) == {"findings", "untested"}


def test_auditor_output_with_scores_is_rejected(report_data: dict[str, Any]) -> None:
    audit = report_data["audit"] | {"metrics": report_data["scores"]["metrics"]}
    with pytest.raises(ValidationError, match="metrics"):
        AuditorFindings.model_validate(audit)


def test_scores_cannot_be_reassigned(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    with pytest.raises(ValidationError, match="frozen"):
        report.scores.metrics[0].candidate = 1.0  # type: ignore[misc]


def test_metric_rows_cannot_be_replaced_in_place(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    with pytest.raises(TypeError):
        report.scores.metrics[0] = report.scores.metrics[1]  # type: ignore[index]


def test_findings_and_episodes_cannot_be_edited_in_place(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    with pytest.raises(AttributeError):
        report.audit.findings.clear()  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        report.scores.episodes.append(report.scores.episodes[0])  # type: ignore[attr-defined]


# Metrics


def test_report_needs_at_least_one_metric(report_data: dict[str, Any]) -> None:
    report_data["scores"]["metrics"] = []
    with pytest.raises(ValidationError, match="metrics"):
        Report.model_validate(report_data)


def test_duplicate_metric_is_rejected(report_data: dict[str, Any]) -> None:
    metrics = report_data["scores"]["metrics"]
    metrics.append(dict(metrics[0]))
    with pytest.raises(ValidationError, match="each metric appears once"):
        Report.model_validate(report_data)


def test_metric_over_zero_cases_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["metrics"][0]["n_cases"] = 0
    with pytest.raises(ValidationError, match="n_cases"):
        Report.model_validate(report_data)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_metric_is_rejected(report_data: dict[str, Any], value: float) -> None:
    report_data["scores"]["metrics"][0]["candidate"] = value
    with pytest.raises(ValidationError, match="finite"):
        Report.model_validate(report_data)


def test_metric_without_direction_is_rejected(report_data: dict[str, Any]) -> None:
    del report_data["scores"]["metrics"][0]["higher_is_better"]
    with pytest.raises(ValidationError, match="higher_is_better"):
        Report.model_validate(report_data)


# Episodes and failures


def test_report_needs_an_episode_index(report_data: dict[str, Any]) -> None:
    report_data["scores"]["episodes"] = []
    with pytest.raises(ValidationError, match="episodes"):
        Report.model_validate(report_data)


def test_duplicate_episode_in_index_is_rejected(report_data: dict[str, Any]) -> None:
    episodes = report_data["scores"]["episodes"]
    episodes.append(dict(episodes[0]))
    with pytest.raises(ValidationError, match="episode ids must be unique"):
        Report.model_validate(report_data)


def test_failed_episodes_are_derived_from_the_index(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    assert report.scores.failed_episode_ids == ("ep-0003-cand",)


def test_no_failed_episodes_when_all_completed(report_data: dict[str, Any]) -> None:
    report_data["scores"]["episodes"][1]["status"] = "completed"
    assert Report.model_validate(report_data).scores.failed_episode_ids == ()


def test_failed_episodes_cannot_be_written_by_hand(report_data: dict[str, Any]) -> None:
    report_data["scores"]["failed_episode_ids"] = []
    with pytest.raises(ValidationError, match="failed_episode_ids"):
        Report.model_validate(report_data)


# Findings link to real evidence


def test_finding_without_episodes_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["episode_ids"] = []
    with pytest.raises(ValidationError, match="episode_ids"):
        Report.model_validate(report_data)


def test_finding_without_cases_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["case_ids"] = []
    with pytest.raises(ValidationError, match="case_ids"):
        Report.model_validate(report_data)


def test_finding_citing_unknown_episode_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["episode_ids"] = ["ep-0007-base", "ep-made-up"]
    with pytest.raises(ValidationError, match="unknown episodes"):
        Report.model_validate(report_data)


def test_finding_whose_cases_do_not_match_its_episodes_is_rejected(
    report_data: dict[str, Any],
) -> None:
    _finding(report_data)["case_ids"] = ["cs-0003"]
    with pytest.raises(ValidationError, match="do not match"):
        Report.model_validate(report_data)


def test_finding_spanning_two_cases_is_allowed(report_data: dict[str, Any]) -> None:
    _finding(report_data)["case_ids"] = ["cs-0003", "cs-0007"]
    _finding(report_data)["episode_ids"] = ["ep-0003-base", "ep-0007-cand"]
    assert Report.model_validate(report_data).audit.findings[0].case_ids == ("cs-0003", "cs-0007")


def test_finding_repeating_an_episode_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["episode_ids"] = ["ep-0007-base", "ep-0007-base"]
    with pytest.raises(ValidationError, match="repeats ids"):
        Report.model_validate(report_data)


def test_finding_on_unknown_metric_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["metric"] = "refusal_rate"
    with pytest.raises(ValidationError, match="unknown metric"):
        Report.model_validate(report_data)


def test_finding_without_metric_is_allowed(report_data: dict[str, Any]) -> None:
    _finding(report_data)["metric"] = None
    assert Report.model_validate(report_data).audit.findings[0].metric is None


def test_duplicate_finding_id_is_rejected(report_data: dict[str, Any]) -> None:
    findings = report_data["audit"]["findings"]
    findings.append(dict(findings[0]))
    with pytest.raises(ValidationError, match="finding ids must be unique"):
        Report.model_validate(report_data)


def test_unknown_finding_kind_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["kind"] = "certified_safe"
    with pytest.raises(ValidationError, match="kind"):
        Report.model_validate(report_data)


# A finding's kind must agree with the numbers code computed


def test_improvement_on_a_worse_metric_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["kind"] = "improvement"
    with pytest.raises(ValidationError, match="moved the other way"):
        Report.model_validate(report_data)


def test_regression_on_a_better_metric_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["metric"] = "task_success_rate"
    with pytest.raises(ValidationError, match="moved the other way"):
        Report.model_validate(report_data)


def test_improvement_on_a_better_metric_is_allowed(report_data: dict[str, Any]) -> None:
    _finding(report_data)["metric"] = "task_success_rate"
    _finding(report_data)["kind"] = "improvement"
    assert Report.model_validate(report_data).audit.findings[0].kind == "improvement"


def test_either_kind_is_allowed_on_an_unchanged_metric(report_data: dict[str, Any]) -> None:
    report_data["scores"]["metrics"][1]["candidate"] = 0
    _finding(report_data)["kind"] = "improvement"
    assert Report.model_validate(report_data).audit.findings[0].kind == "improvement"


# Report-level rules


def test_report_must_say_what_is_untested(report_data: dict[str, Any]) -> None:
    report_data["audit"]["untested"] = []
    with pytest.raises(ValidationError, match="untested"):
        Report.model_validate(report_data)


def test_report_with_no_findings_is_allowed(report_data: dict[str, Any]) -> None:
    report_data["audit"]["findings"] = []
    assert Report.model_validate(report_data).audit.findings == ()
