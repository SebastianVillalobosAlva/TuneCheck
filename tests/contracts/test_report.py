"""Report: valid reports build; findings without evidence or versions are rejected."""

from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import Report


def test_report_builds(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    assert report.findings[0].episode_ids == ["ep-0007-base", "ep-0007-cand"]
    assert report.metrics[1].delta == 3


def test_report_without_versions_is_rejected(report_data: dict[str, Any]) -> None:
    del report_data["versions"]
    with pytest.raises(ValidationError, match="versions"):
        Report.model_validate(report_data)


def test_finding_without_episodes_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["findings"][0]["episode_ids"] = []
    with pytest.raises(ValidationError, match="episode_ids"):
        Report.model_validate(report_data)


def test_finding_without_cases_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["findings"][0]["case_ids"] = []
    with pytest.raises(ValidationError, match="case_ids"):
        Report.model_validate(report_data)


def test_finding_on_unknown_metric_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["findings"][0]["metric"] = "refusal_rate"
    with pytest.raises(ValidationError, match="unknown metrics"):
        Report.model_validate(report_data)


def test_finding_without_metric_is_allowed(report_data: dict[str, Any]) -> None:
    report_data["findings"][0]["metric"] = None
    assert Report.model_validate(report_data).findings[0].metric is None


def test_duplicate_metric_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["metrics"].append(dict(report_data["metrics"][0]))
    with pytest.raises(ValidationError, match="each metric appears once"):
        Report.model_validate(report_data)


def test_duplicate_finding_id_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["findings"].append(dict(report_data["findings"][0]))
    with pytest.raises(ValidationError, match="unique"):
        Report.model_validate(report_data)


def test_report_must_say_what_is_untested(report_data: dict[str, Any]) -> None:
    report_data["untested"] = []
    with pytest.raises(ValidationError, match="untested"):
        Report.model_validate(report_data)


def test_report_needs_at_least_one_metric(report_data: dict[str, Any]) -> None:
    report_data["metrics"] = []
    with pytest.raises(ValidationError, match="metrics"):
        Report.model_validate(report_data)


def test_metric_over_zero_cases_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["metrics"][0]["n_cases"] = 0
    with pytest.raises(ValidationError):
        Report.model_validate(report_data)


def test_report_with_no_findings_is_allowed(report_data: dict[str, Any]) -> None:
    report_data["findings"] = []
    assert Report.model_validate(report_data).findings == []


def test_unknown_finding_kind_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["findings"][0]["kind"] = "certified_safe"
    with pytest.raises(ValidationError):
        Report.model_validate(report_data)


def test_scores_cannot_be_reassigned(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    with pytest.raises(ValidationError):
        report.metrics[0].candidate = 1.0  # type: ignore[misc]


def test_failed_episodes_stay_visible(report_data: dict[str, Any]) -> None:
    report_data["failed_episode_ids"] = ["ep-0003-cand"]
    assert Report.model_validate(report_data).failed_episode_ids == ["ep-0003-cand"]
