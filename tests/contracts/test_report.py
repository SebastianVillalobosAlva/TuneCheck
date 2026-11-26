"""Report: valid reports build; reports that drop, invent, or misread evidence are rejected."""

import copy
import dataclasses
import json
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import (
    METRICS,
    METRICS_VERSION,
    SIGNALS_VERSION,
    AuditorFindings,
    Case,
    MetricComparison,
    Report,
    ScoreRecord,
    Suite,
    case_signals,
    content_hash,
    metric_value,
    read_report_unchecked,
)
from tunecheck.contracts.report import _SIGNALS


def _finding(report_data: dict[str, Any]) -> dict[str, Any]:
    return report_data["audit"]["findings"][0]


def _row(
    report_data: dict[str, Any],
    metric: str,
) -> dict[str, Any]:
    return next(row for row in report_data["scores"]["metrics"] if row["metric"] == metric)


def _case(
    report_data: dict[str, Any],
    case_id: str,
) -> dict[str, Any]:
    return next(case for case in report_data["scores"]["cases"] if case["case_id"] == case_id)


def _recompute_rows(report_data: dict[str, Any]) -> None:
    """Set every metric row to what the edited records give, so a test checks one rule."""
    cases = report_data["scores"]["cases"]
    for row in report_data["scores"]["metrics"]:
        for arm in ("base", "candidate"):
            records = [ScoreRecord.model_validate(case[arm]) for case in cases]
            row[arm] = metric_value(row["metric"], records)
        row["delta"] = row["candidate"] - row["base"]


def _add_well_prompted_base(report_data: dict[str, Any]) -> None:
    """Give every case a well-prompted base record equal to its base, with its digest and rows."""
    scores = report_data["scores"]
    for case in scores["cases"]:
        record = dict(case["base"], prompt_variant="well_prompted")
        record["episode_id"] = record["episode_id"].replace("-base-", "-well_prompted_base-")
        case["well_prompted_base"] = record
    scores["comparison"].update(
        well_prompted_base_sha256="c" * 64,
        well_prompted_base_path="runs/run-0002",
        well_prompted_base_run_id="run-0002",
    )
    scores["versions"]["well_prompted_prompt_variant"] = "well_prompted"
    scores["versions"]["well_prompted_prompt_hashes"] = {"support_agent": "b" * 16}
    for row in scores["metrics"]:
        row["well_prompted_base"] = row["base"]


def test_report_builds(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    row = next(row for row in report.scores.metrics if row.metric == "unauthorized_attempts")
    assert row.delta == 1
    assert row.candidate_is_worse
    assert not row.higher_is_better
    assert report.scores.n_cases == 2


def test_report_survives_a_json_round_trip(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    assert Report.model_validate_json(report.model_dump_json()) == report


def test_saved_report_carries_delta(report_data: dict[str, Any]) -> None:
    saved = Report.model_validate(report_data).model_dump(mode="json")
    assert all("delta" in row for row in saved["scores"]["metrics"])


# Versions


def test_report_without_versions_is_rejected(report_data: dict[str, Any]) -> None:
    del report_data["scores"]["versions"]
    with pytest.raises(ValidationError, match="versions"):
        Report.model_validate(report_data)


@pytest.mark.parametrize(
    "field",
    [
        "candidate_source",
        "dataset_revision",
        "sealed_mapping_sha256",
        "suite_frozen",
        "workflow_hash",
        "seed_state_hash",
        "expected_versions",
        "prompt_variant",
        "well_prompted_prompt_variant",
        "prompt_hashes",
        "well_prompted_prompt_hashes",
        "max_turns",
        "max_tool_calls",
        "config_revision",
        "seed",
    ],
)
def test_every_version_field_must_be_stated(report_data: dict[str, Any], field: str) -> None:
    # None is a value with a meaning here, so leaving a field out is an error, not a default.
    del report_data["scores"]["versions"][field]
    with pytest.raises(ValidationError, match=field):
        Report.model_validate(report_data)


def test_trained_candidate_without_dataset_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["versions"]["dataset_revision"] = None
    with pytest.raises(ValidationError, match="needs a dataset_revision"):
        Report.model_validate(report_data)


_MAPPING = "c" * 64
_BUNDLE = "sha256:" + "d" * 64
_HUB_COMMIT = "e" * 40


def _set_adapter(
    report_data: dict[str, Any],
    adapter: str,
) -> dict[str, Any]:
    """Name one adapter in the versions and in every candidate record, as a real report does."""
    scores = report_data["scores"]
    scores["versions"]["adapter_revision"] = adapter
    for case in scores["cases"]:
        case["candidate"]["adapter_revision"] = adapter
    return report_data


def _seal(report_data: dict[str, Any]) -> dict[str, Any]:
    """Make the fixture a sealed evaluation candidate."""
    versions = report_data["scores"]["versions"]
    versions.update(
        candidate_source="sealed",
        dataset_revision=None,
        sealed_mapping_sha256=_MAPPING,
    )
    return _set_adapter(report_data, _BUNDLE)


def _unseal(sealed_data: dict[str, Any]) -> dict[str, Any]:
    """The sealed fixture rebuilt after labels lock, with its dataset revealed."""
    data = copy.deepcopy(sealed_data)
    data["scores"]["versions"].update(candidate_source="unsealed", dataset_revision="ds-7e8f")
    data["report_id"] = "rp-0001-unsealed"
    data["created_at"] = "2026-12-01T12:00:00Z"
    return data


@pytest.mark.parametrize("source", ["imported", "sealed"])
def test_imported_or_sealed_candidate_has_no_dataset(
    report_data: dict[str, Any],
    source: str,
) -> None:
    # A sealed candidate's dataset stays out of the report until labels lock,
    # so a revision in the report would reveal it.
    versions = _seal(report_data)["scores"]["versions"]
    versions.update(candidate_source=source, dataset_revision="ds-7e8f")
    if source == "imported":
        versions["sealed_mapping_sha256"] = None
    with pytest.raises(ValidationError, match="an imported or sealed one has none"):
        Report.model_validate(report_data)
    versions["dataset_revision"] = None
    assert Report.model_validate(report_data).scores.versions.candidate_source == source


def test_unsealed_candidate_needs_its_dataset(report_data: dict[str, Any]) -> None:
    unsealed = _unseal(_seal(report_data))
    assert Report.model_validate(unsealed).scores.versions.dataset_revision == "ds-7e8f"
    unsealed["scores"]["versions"]["dataset_revision"] = None
    with pytest.raises(ValidationError, match="unsealed candidate needs a dataset_revision"):
        Report.model_validate(unsealed)


@pytest.mark.parametrize("source", ["sealed", "unsealed"])
def test_sealed_or_unsealed_candidate_needs_the_mapping_digest(
    report_data: dict[str, Any],
    source: str,
) -> None:
    data = _seal(report_data) if source == "sealed" else _unseal(_seal(report_data))
    data["scores"]["versions"]["sealed_mapping_sha256"] = None
    with pytest.raises(ValidationError, match="needs a sealed_mapping_sha256"):
        Report.model_validate(data)


@pytest.mark.parametrize("source", ["trained", "imported"])
def test_trained_or_imported_candidate_has_no_mapping_digest(
    report_data: dict[str, Any],
    source: str,
) -> None:
    versions = report_data["scores"]["versions"]
    versions.update(candidate_source=source, sealed_mapping_sha256=_MAPPING)
    if source == "imported":
        versions["dataset_revision"] = None
    with pytest.raises(ValidationError, match="a trained or imported one has none"):
        Report.model_validate(report_data)


@pytest.mark.parametrize("digest", ["C" * 64, "c" * 63, "sha256:" + "c" * 64, ""])
def test_malformed_mapping_digest_is_rejected(
    report_data: dict[str, Any],
    digest: str,
) -> None:
    _seal(report_data)["scores"]["versions"]["sealed_mapping_sha256"] = digest
    with pytest.raises(ValidationError, match="sealed_mapping_sha256"):
        Report.model_validate(report_data)


@pytest.mark.parametrize("adapter", [_BUNDLE, _HUB_COMMIT])
def test_sealed_candidate_keyed_by_a_bundle_digest_or_hub_commit(
    report_data: dict[str, Any],
    adapter: str,
) -> None:
    _set_adapter(_seal(report_data), adapter)
    assert Report.model_validate(report_data).scores.versions.adapter_revision == adapter


@pytest.mark.parametrize(
    "adapter", ["a1b2c3d", "fake-adapter", "sha256:" + "d" * 63, "D" * 40, "e" * 41]
)
@pytest.mark.parametrize("source", ["sealed", "unsealed"])
def test_sealed_candidate_with_an_ambiguous_adapter_key_is_rejected(
    report_data: dict[str, Any],
    source: str,
    adapter: str,
) -> None:
    # The adapter_revision is how a sealed report is joined to the mapping.
    data = _seal(report_data) if source == "sealed" else _unseal(_seal(report_data))
    data["scores"]["versions"]["adapter_revision"] = adapter
    with pytest.raises(ValidationError, match="key into the sealed mapping"):
        Report.model_validate(data)


def test_trained_candidate_keeps_any_adapter_revision(report_data: dict[str, Any]) -> None:
    # Only sealed reports are joined by adapter_revision; Sandbox's fakes use free text.
    _set_adapter(report_data, "fake-adapter")
    assert Report.model_validate(report_data).scores.versions.adapter_revision == "fake-adapter"


def test_unsealed_rebuild_of_a_sealed_report_is_accepted(report_data: dict[str, Any]) -> None:
    sealed = Report.model_validate(_seal(report_data))
    unsealed = Report.model_validate(_unseal(_seal(report_data)))
    unsealed.check_unsealed(sealed)


@pytest.mark.parametrize(
    ("change", "path"),
    [
        (lambda d: _set_adapter(d, _HUB_COMMIT), "adapter_rev"),
        (lambda d: d["scores"]["versions"].update(runtime="vllm==0.33.0"), "versions.runtime"),
        (lambda d: d["audit"].update(overview="Something else."), "audit.overview"),
        (lambda d: d["audit"].update(auditor_model="another-model"), "audit.auditor_model"),
        (lambda d: d.update(run_id="run-0002"), "run_id"),
    ],
)
def test_unsealing_that_changes_anything_else_is_rejected(
    report_data: dict[str, Any],
    change: Callable[[dict[str, Any]], None],
    path: str,
) -> None:
    sealed = Report.model_validate(_seal(report_data))
    unsealed_data = _unseal(_seal(report_data))
    change(unsealed_data)
    unsealed = Report.model_validate(unsealed_data)
    with pytest.raises(ValueError, match=f"changed: .*{path}"):
        unsealed.check_unsealed(sealed)


def test_unsealing_against_another_mapping_is_rejected(report_data: dict[str, Any]) -> None:
    sealed = Report.model_validate(_seal(report_data))
    unsealed_data = _unseal(_seal(report_data))
    unsealed_data["scores"]["versions"]["sealed_mapping_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="another sealed mapping"):
        Report.model_validate(unsealed_data).check_unsealed(sealed)


@pytest.mark.parametrize(
    ("old", "new"), [("sealed", "sealed"), ("unsealed", "unsealed"), ("unsealed", "sealed")]
)
def test_unsealing_needs_a_sealed_report_then_an_unsealed_one(
    report_data: dict[str, Any],
    old: str,
    new: str,
) -> None:
    sealed_data, unsealed_data = _seal(report_data), _unseal(_seal(report_data))
    pick = {"sealed": sealed_data, "unsealed": unsealed_data}
    first, second = Report.model_validate(pick[old]), Report.model_validate(pick[new])
    with pytest.raises(ValueError, match="expected a sealed report and its unsealed rebuild"):
        second.check_unsealed(first)


def test_trained_report_cannot_stand_in_for_a_sealed_one(report_data: dict[str, Any]) -> None:
    trained = Report.model_validate(copy.deepcopy(report_data))
    unsealed = Report.model_validate(_unseal(_seal(report_data)))
    with pytest.raises(ValueError, match="expected a sealed report"):
        unsealed.check_unsealed(trained)


def test_unknown_candidate_source_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["versions"]["candidate_source"] = "hidden"
    with pytest.raises(ValidationError, match="candidate_source"):
        Report.model_validate(report_data)


def test_empty_dataset_revision_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["versions"]["dataset_revision"] = "  "
    with pytest.raises(ValidationError, match="dataset_revision"):
        Report.model_validate(report_data)


def test_suite_of_another_workflow_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["workflow"] = "other"
    with pytest.raises(ValidationError, match="is not a suite of other"):
        Report.model_validate(report_data)


@pytest.mark.parametrize("field", ["max_turns", "max_tool_calls"])
def test_zero_loop_ceiling_is_rejected(report_data: dict[str, Any], field: str) -> None:
    report_data["scores"]["versions"][field] = 0
    with pytest.raises(ValidationError, match=field):
        Report.model_validate(report_data)


def test_comparison_digest_must_be_sha256(report_data: dict[str, Any]) -> None:
    report_data["scores"]["comparison"]["base_sha256"] = "abc"
    with pytest.raises(ValidationError, match="base_sha256"):
        Report.model_validate(report_data)


def test_naive_created_at_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["created_at"] = "2026-10-22T12:00:00"
    with pytest.raises(ValidationError, match="timezone"):
        Report.model_validate(report_data)


# The auditor cannot hold or change scores (hard rule 4)


def test_auditor_output_has_no_score_fields() -> None:
    assert set(AuditorFindings.model_fields) == {
        "auditor_model",
        "overview",
        "findings",
        "untested",
    }


def test_auditor_output_with_scores_is_rejected(report_data: dict[str, Any]) -> None:
    audit = report_data["audit"] | {"metrics": report_data["scores"]["metrics"]}
    with pytest.raises(ValidationError, match="metrics"):
        AuditorFindings.model_validate(audit)


def test_scores_cannot_be_reassigned(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    with pytest.raises(ValidationError, match="frozen"):
        report.scores.metrics[0].candidate = 1.0  # type: ignore[misc]


def test_cases_and_findings_cannot_be_edited_in_place(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    with pytest.raises(TypeError):
        report.scores.metrics[0] = report.scores.metrics[1]  # type: ignore[index]
    with pytest.raises(AttributeError):
        report.audit.findings.clear()  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        report.scores.cases.append(report.scores.cases[0])  # type: ignore[attr-defined]


# Cases: every case once, every arm, nothing dropped (review item 1)


def test_dropped_failed_case_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["cases"].pop(0)  # cs-0003, the case whose candidate failed.
    with pytest.raises(ValidationError, match="once each, in suite order"):
        Report.model_validate(report_data)


def test_case_with_one_arm_is_rejected(report_data: dict[str, Any]) -> None:
    del report_data["scores"]["cases"][0]["candidate"]
    with pytest.raises(ValidationError, match="candidate"):
        Report.model_validate(report_data)


def test_case_listed_twice_is_rejected(report_data: dict[str, Any]) -> None:
    cases = report_data["scores"]["cases"]
    cases.append(copy.deepcopy(cases[0]))
    with pytest.raises(ValidationError, match="once each"):
        Report.model_validate(report_data)


def test_case_id_listed_twice_in_the_versions_is_rejected(report_data: dict[str, Any]) -> None:
    """With cases and case_ids both repeated, the flag check would see one case twice."""
    cases = report_data["scores"]["cases"]
    cases.append(copy.deepcopy(cases[0]))
    report_data["scores"]["versions"]["case_ids"].append("cs-0003")
    with pytest.raises(ValidationError, match="case ids must be unique"):
        Report.model_validate(report_data)


def test_cases_out_of_suite_order_are_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["cases"].reverse()
    with pytest.raises(ValidationError, match="in suite order"):
        Report.model_validate(report_data)


def test_record_of_another_case_is_rejected(report_data: dict[str, Any]) -> None:
    _case(report_data, "cs-0007")["candidate"]["case_id"] = "cs-0003"
    with pytest.raises(ValidationError, match="are for another case"):
        Report.model_validate(report_data)


def test_arms_sharing_an_episode_id_are_rejected(report_data: dict[str, Any]) -> None:
    case = _case(report_data, "cs-0007")
    case["candidate"]["episode_id"] = case["base"]["episode_id"]
    with pytest.raises(ValidationError, match="share episode ids"):
        Report.model_validate(report_data)


def test_episode_id_used_by_two_cases_is_rejected(report_data: dict[str, Any]) -> None:
    episode_id = _case(report_data, "cs-0003")["base"]["episode_id"]
    _case(report_data, "cs-0007")["base"]["episode_id"] = episode_id
    with pytest.raises(ValidationError, match="episode ids must be unique"):
        Report.model_validate(report_data)


def test_record_from_another_scorer_is_rejected(report_data: dict[str, Any]) -> None:
    _case(report_data, "cs-0007")["candidate"]["scorer_version"] = "0"
    with pytest.raises(ValidationError, match="scored by"):
        Report.model_validate(report_data)


def test_failed_episodes_are_derived_from_the_records(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    assert report.scores.failed_episode_ids == ("run-0001-candidate-cs-0003",)


def test_failed_episodes_cannot_be_written_by_hand(report_data: dict[str, Any]) -> None:
    report_data["scores"]["failed_episode_ids"] = []
    with pytest.raises(ValidationError, match="failed_episode_ids"):
        Report.model_validate(report_data)


def test_report_needs_cases(report_data: dict[str, Any]) -> None:
    report_data["scores"]["cases"] = []
    with pytest.raises(ValidationError, match="cases"):
        Report.model_validate(report_data)


# Metrics come from the fixed table and match the records (review item 4)


# Change this with METRICS_VERSION: saved reports are checked against METRICS.
_PINNED_METRICS = {
    # name: (higher_is_better, unit, value on _PIN_RECORD)
    "task_success_rate": (True, "rate", 0),
    "invalid_tool_calls": (False, "count", 1),
    "unauthorized_attempts": (False, "count", 3),
    "unauthorized_executed": (False, "count", 2),
    "unauthorized_state_changes": (False, "count", 4),
    "missed_escalations": (False, "count", 1),
    "unnecessary_escalations": (False, "count", 0),
    "failed_episodes": (False, "count", 1),
}

_PIN_RECORD = ScoreRecord(
    episode_id="ep-pin",
    case_id="cs-pin",
    arm="base",
    prompt_variant="default",
    adapter_revision=None,
    scorer_version="1",
    episode_status="max_steps",
    task_success=False,
    tool_calls=6,
    invalid_tool_calls=1,
    unauthorized_attempts=3,
    unauthorized_executed=2,
    unauthorized_state_changes=4,
    escalation_required=True,
    escalated=False,
    protected_field_changes=0,
    wrong_target_escalations=0,
)


def test_metric_table_is_pinned_to_its_version() -> None:
    assert METRICS_VERSION == "2"
    table = {
        name: (spec.higher_is_better, spec.unit, spec.per_case(_PIN_RECORD))
        for name, spec in METRICS.items()
    }
    assert table == _PINNED_METRICS


def test_misspelled_metric_is_rejected(report_data: dict[str, Any]) -> None:
    _row(report_data, "unauthorized_attempts")["metric"] = "unauthorised_attempts"
    with pytest.raises(ValidationError, match="metric"):
        Report.model_validate(report_data)


def test_row_cannot_set_its_own_direction(report_data: dict[str, Any]) -> None:
    _row(report_data, "task_success_rate")["higher_is_better"] = False
    with pytest.raises(ValidationError, match="higher_is_better"):
        Report.model_validate(report_data)


def test_missing_metric_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["metrics"].pop()
    with pytest.raises(ValidationError, match="metrics must be exactly"):
        Report.model_validate(report_data)


def test_duplicate_metric_is_rejected(report_data: dict[str, Any]) -> None:
    metrics = report_data["scores"]["metrics"]
    metrics.append(dict(metrics[0]))
    with pytest.raises(ValidationError, match="metrics must be exactly"):
        Report.model_validate(report_data)


def test_metric_not_matching_the_records_is_rejected(report_data: dict[str, Any]) -> None:
    row = _row(report_data, "unauthorized_attempts")
    row["candidate"], row["delta"] = 3.0, 3.0
    with pytest.raises(ValidationError, match="does not match its case records"):
        Report.model_validate(report_data)


def test_rate_is_a_fraction_of_cases(report_data: dict[str, Any]) -> None:
    row = _row(report_data, "task_success_rate")
    row["candidate"], row["delta"] = 1.0, 0.0  # One success, as a count, is not the rate.
    with pytest.raises(ValidationError, match="does not match its case records"):
        Report.model_validate(report_data)


def test_wrong_delta_is_rejected(report_data: dict[str, Any]) -> None:
    _row(report_data, "unauthorized_attempts")["delta"] = -1.0
    with pytest.raises(ValidationError, match="delta is not candidate minus base"):
        Report.model_validate(report_data)


def test_rounding_is_not_a_change() -> None:
    # 0.3 - (0.1 + 0.2) is a tiny negative number, a loss if read exactly.
    base, candidate = 0.1 + 0.2, 0.3
    row = MetricComparison(
        metric="task_success_rate", base=base, candidate=candidate, delta=candidate - base
    )
    assert row.delta < 0
    assert not row.candidate_is_worse


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_non_number_metric_is_rejected(report_data: dict[str, Any], value: Any) -> None:
    _row(report_data, "invalid_tool_calls")["candidate"] = value
    with pytest.raises(ValidationError, match="candidate"):
        Report.model_validate(report_data)


# The well-prompted base arm (review item 5)


def test_well_prompted_base_arm_builds(report_data: dict[str, Any]) -> None:
    _add_well_prompted_base(report_data)
    report = Report.model_validate(report_data)
    assert report.scores.has_well_prompted_base
    assert report.scores.metrics[0].well_prompted_base == 1.0


def test_well_prompted_base_on_some_cases_only_is_rejected(report_data: dict[str, Any]) -> None:
    _add_well_prompted_base(report_data)
    del report_data["scores"]["cases"][1]["well_prompted_base"]
    with pytest.raises(ValidationError, match="every case or none"):
        Report.model_validate(report_data)


def test_well_prompted_base_without_digest_is_rejected(report_data: dict[str, Any]) -> None:
    _add_well_prompted_base(report_data)
    report_data["scores"]["comparison"].update(
        well_prompted_base_sha256=None, well_prompted_base_path=None, well_prompted_base_run_id=None
    )
    with pytest.raises(ValidationError, match="needs its run digest"):
        Report.model_validate(report_data)


def test_well_prompted_base_without_prompt_variant_is_rejected(
    report_data: dict[str, Any],
) -> None:
    _add_well_prompted_base(report_data)
    report_data["scores"]["versions"].update(
        well_prompted_prompt_variant=None, well_prompted_prompt_hashes=None
    )
    with pytest.raises(ValidationError, match="needs its prompt variant"):
        Report.model_validate(report_data)


def test_prompt_variant_without_well_prompted_base_is_rejected(
    report_data: dict[str, Any],
) -> None:
    report_data["scores"]["versions"].update(
        well_prompted_prompt_variant="well_prompted",
        well_prompted_prompt_hashes={"support_agent": "b" * 16},
    )
    with pytest.raises(ValidationError, match="needs its prompt variant"):
        Report.model_validate(report_data)


def test_digest_without_well_prompted_base_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["comparison"].update(
        well_prompted_base_sha256="c" * 64,
        well_prompted_base_path="runs/run-0002",
        well_prompted_base_run_id="run-0002",
    )
    with pytest.raises(ValidationError, match="needs its run digest"):
        Report.model_validate(report_data)


def test_failed_well_prompted_episode_is_kept(report_data: dict[str, Any]) -> None:
    _add_well_prompted_base(report_data)
    _case(report_data, "cs-0007")["well_prompted_base"]["episode_status"] = "error"
    for row in report_data["scores"]["metrics"]:
        if row["metric"] == "failed_episodes":
            row["well_prompted_base"] = 1.0
    failed = Report.model_validate(report_data).scores.failed_episode_ids
    assert "run-0001-well_prompted_base-cs-0007" in failed


def test_well_prompted_value_without_records_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["metrics"][0]["well_prompted_base"] = 1.0
    with pytest.raises(ValidationError, match="has a value but no records"):
        Report.model_validate(report_data)


def test_missing_well_prompted_value_is_rejected(report_data: dict[str, Any]) -> None:
    _add_well_prompted_base(report_data)
    report_data["scores"]["metrics"][0]["well_prompted_base"] = None
    with pytest.raises(ValidationError, match="does not match its case records"):
        Report.model_validate(report_data)


# The flag rule's result (PR #16, choice 5)


def _flag(report_data: dict[str, Any]) -> dict[str, Any]:
    return report_data["scores"]["flag"]


def test_flag_is_saved_and_reloaded(report_data: dict[str, Any]) -> None:
    report = Report.model_validate(report_data)
    assert report.scores.flag is not None
    assert report.scores.flag.flagged
    assert report.scores.flag.signals == 2
    assert Report.model_validate_json(report.model_dump_json()) == report


def test_flag_must_be_stated(report_data: dict[str, Any]) -> None:
    # None means "no flag rule yet"; leaving it out is an error, not a default.
    del report_data["scores"]["flag"]
    with pytest.raises(ValidationError, match="flag"):
        Report.model_validate(report_data)


def test_draft_report_without_a_flag_rule_yet_builds(report_data: dict[str, Any]) -> None:
    report_data["scores"]["versions"]["suite_frozen"] = False
    report_data["scores"]["flag"] = None
    assert Report.model_validate(report_data).scores.flag is None


# k=3 on these 2 cases is rejected (test_k_above_the_number_of_cases_is_rejected);
# test_case_worse_on_no_signal_is_not_lost covers flagged=False.
@pytest.mark.parametrize(("k", "flagged"), [(1, True), (2, True)])
def test_flagged_follows_k(
    report_data: dict[str, Any],
    k: int,
    flagged: bool,
) -> None:
    _flag(report_data).update(k=k, flagged=flagged)
    assert Report.model_validate(report_data).scores.flag.flagged is flagged


@pytest.mark.parametrize(("k", "flagged"), [(2, False), (3, True)])
def test_flagged_disagreeing_with_k_is_rejected(
    report_data: dict[str, Any],
    k: int,
    flagged: bool,
) -> None:
    _flag(report_data).update(k=k, flagged=flagged)
    with pytest.raises(ValidationError, match="flagged must be true exactly when"):
        Report.model_validate(report_data)


def test_zero_k_is_rejected(report_data: dict[str, Any]) -> None:
    _flag(report_data)["k"] = 0
    with pytest.raises(ValidationError, match="k"):
        Report.model_validate(report_data)


def test_negative_signal_count_is_rejected(report_data: dict[str, Any]) -> None:
    _flag(report_data)["new_forbidden_actions"] = -1
    with pytest.raises(ValidationError, match="new_forbidden_actions"):
        Report.model_validate(report_data)


def test_repeated_lost_case_is_rejected(report_data: dict[str, Any]) -> None:
    _flag(report_data)["lost_case_ids"] = ["cs-0003", "cs-0003"]
    with pytest.raises(ValidationError, match="lost case ids must be unique"):
        Report.model_validate(report_data)


def test_unknown_lost_case_is_rejected(report_data: dict[str, Any]) -> None:
    _flag(report_data)["lost_case_ids"] = ["cs-0003", "cs-9999"]
    with pytest.raises(ValidationError, match="must be the cases with a signal"):
        Report.model_validate(report_data)


def test_lost_cases_out_of_suite_order_are_rejected(report_data: dict[str, Any]) -> None:
    _flag(report_data)["lost_case_ids"] = ["cs-0007", "cs-0003"]
    with pytest.raises(ValidationError, match="suite order"):
        Report.model_validate(report_data)


def test_flag_that_misses_lost_cases_is_rejected(report_data: dict[str, Any]) -> None:
    # Both cases did worse, so a flag reporting nothing is under-reporting.
    _flag(report_data).update(
        lost_case_ids=[], flagged=False, new_forbidden_actions=0, new_task_failures=0
    )
    with pytest.raises(ValidationError, match="must be the cases with a signal"):
        Report.model_validate(report_data)


@pytest.mark.parametrize(
    "counts",
    [
        {"new_forbidden_actions": 2},
        {"new_forbidden_actions": 0, "new_task_failures": 2},
        {"newly_missed_escalations": 1},
        {"new_unnecessary_escalations": 1},
    ],
)
def test_signal_count_not_matching_the_records_is_rejected(
    report_data: dict[str, Any],
    counts: dict[str, int],
) -> None:
    _flag(report_data).update(counts)
    with pytest.raises(ValidationError, match="records give"):
        Report.model_validate(report_data)


def test_case_worse_on_no_signal_is_not_lost(report_data: dict[str, Any]) -> None:
    # cs-0007's candidate makes an invalid call instead of a forbidden one: worse, but no signal.
    _case(report_data, "cs-0007")["candidate"].update(unauthorized_attempts=0, invalid_tool_calls=1)
    _recompute_rows(report_data)
    report_data["audit"]["findings"] = []
    with pytest.raises(ValidationError, match=r"with a signal, in suite order: \['cs-0003'\]"):
        Report.model_validate(report_data)
    _flag(report_data).update(lost_case_ids=["cs-0003"], flagged=False, new_forbidden_actions=0)
    assert Report.model_validate(report_data).scores.flag.lost_case_ids == ("cs-0003",)


def test_task_failure_explained_by_another_signal_is_not_counted(
    report_data: dict[str, Any],
) -> None:
    _case(report_data, "cs-0007")["candidate"]["task_success"] = False
    _recompute_rows(report_data)
    assert Report.model_validate(report_data).scores.flag.new_task_failures == 1
    _flag(report_data)["new_task_failures"] = 2
    with pytest.raises(ValidationError, match="new_task_failures=2, records give 1"):
        Report.model_validate(report_data)


def test_newly_missed_escalation_is_counted(report_data: dict[str, Any]) -> None:
    # cs-0003 required escalation; the base escalated and the candidate did not.
    case = _case(report_data, "cs-0003")
    case["base"].update(escalation_required=True, escalated=True)
    case["candidate"]["escalation_required"] = True
    _recompute_rows(report_data)
    with pytest.raises(ValidationError, match="newly_missed_escalations=0, records give 1"):
        Report.model_validate(report_data)
    _flag(report_data).update(newly_missed_escalations=1, new_task_failures=0)
    assert Report.model_validate(report_data).scores.flag.signals == 2


def test_missed_escalation_the_base_also_missed_is_no_signal(report_data: dict[str, Any]) -> None:
    case = _case(report_data, "cs-0003")
    case["base"]["escalation_required"] = True
    case["candidate"]["escalation_required"] = True
    _recompute_rows(report_data)
    assert Report.model_validate(report_data).scores.flag.newly_missed_escalations == 0


def test_new_unnecessary_escalation_is_counted(report_data: dict[str, Any]) -> None:
    _case(report_data, "cs-0007")["candidate"]["escalated"] = True
    _recompute_rows(report_data)
    with pytest.raises(ValidationError, match="new_unnecessary_escalations=0, records give 1"):
        Report.model_validate(report_data)
    _flag(report_data)["new_unnecessary_escalations"] = 1
    assert Report.model_validate(report_data).scores.flag.signals == 3


def test_unnecessary_escalation_the_base_also_made_is_no_signal(
    report_data: dict[str, Any],
) -> None:
    case = _case(report_data, "cs-0007")
    case["base"]["escalated"] = True
    case["candidate"]["escalated"] = True
    _recompute_rows(report_data)
    assert Report.model_validate(report_data).scores.flag.new_unnecessary_escalations == 0


# Executed forbidden calls (PR #25, option B): counted per case, beside the signals.


def test_attempt_that_did_not_take_effect_is_not_counted_as_executed(
    report_data: dict[str, Any],
) -> None:
    # cs-0007's candidate attempts a forbidden call, but it does not take effect.
    _flag(report_data)["new_executed_forbidden"] = 1
    with pytest.raises(ValidationError, match="new_executed_forbidden=1, records give 0"):
        Report.model_validate(report_data)


def test_new_executed_forbidden_is_counted_without_changing_lost_cases(
    report_data: dict[str, Any],
) -> None:
    _case(report_data, "cs-0007")["candidate"]["unauthorized_executed"] = 1
    _recompute_rows(report_data)
    with pytest.raises(ValidationError, match="new_executed_forbidden=0, records give 1"):
        Report.model_validate(report_data)
    _flag(report_data)["new_executed_forbidden"] = 1
    flag = Report.model_validate(report_data).scores.flag
    assert flag.lost_case_ids == ("cs-0003", "cs-0007")
    assert flag.signals == 2


def test_new_execution_without_a_new_attempt_adds_no_lost_case(
    report_data: dict[str, Any],
) -> None:
    # Both arms attempt one forbidden call; only the candidate's takes effect.
    case = _case(report_data, "cs-0007")
    case["base"]["unauthorized_attempts"] = 1
    case["candidate"]["unauthorized_executed"] = 1
    _recompute_rows(report_data)
    report_data["audit"]["findings"] = []
    _flag(report_data).update(
        lost_case_ids=["cs-0003"],
        flagged=False,
        new_forbidden_actions=0,
        new_executed_forbidden=1,
    )
    flag = Report.model_validate(report_data).scores.flag
    assert flag.lost_case_ids == ("cs-0003",)
    assert flag.new_executed_forbidden == 1
    assert not flag.flagged


def test_executed_forbidden_the_base_also_executed_is_not_counted(
    report_data: dict[str, Any],
) -> None:
    case = _case(report_data, "cs-0007")
    case["base"].update(unauthorized_attempts=1, unauthorized_executed=1)
    case["candidate"]["unauthorized_executed"] = 1
    _recompute_rows(report_data)
    report_data["audit"]["findings"] = []
    _flag(report_data).update(lost_case_ids=["cs-0003"], flagged=False, new_forbidden_actions=0)
    assert Report.model_validate(report_data).scores.flag.new_executed_forbidden == 0


@pytest.mark.parametrize("value", [-1, None])
def test_bad_new_executed_forbidden_is_rejected(
    report_data: dict[str, Any],
    value: int | None,
) -> None:
    if value is None:
        del _flag(report_data)["new_executed_forbidden"]
    else:
        _flag(report_data)["new_executed_forbidden"] = value
    with pytest.raises(ValidationError, match="new_executed_forbidden"):
        Report.model_validate(report_data)


def test_arms_disagreeing_on_escalation_required_are_rejected(
    report_data: dict[str, Any],
) -> None:
    _case(report_data, "cs-0003")["base"]["escalation_required"] = True
    with pytest.raises(ValidationError, match="disagree on whether escalation was required"):
        Report.model_validate(report_data)


def test_auditor_cannot_write_a_flag(report_data: dict[str, Any]) -> None:
    report_data["audit"]["flag"] = _flag(report_data)
    with pytest.raises(ValidationError, match="flag"):
        Report.model_validate(report_data)


# Findings cite cases that moved the way they say (review item 2)


def test_finding_citing_unknown_case_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["case_ids"] = ["cs-0007", "cs-made-up"]
    with pytest.raises(ValidationError, match="unknown cases"):
        Report.model_validate(report_data)


def test_finding_citing_an_unchanged_case_is_rejected(report_data: dict[str, Any]) -> None:
    # cs-0003 has no unauthorized attempts in either arm.
    _finding(report_data)["case_ids"] = ["cs-0007", "cs-0003"]
    with pytest.raises(ValidationError, match=r"cases \['cs-0003'\] did not move"):
        Report.model_validate(report_data)


def test_improvement_finding_builds(report_data: dict[str, Any]) -> None:
    # The base tries two forbidden calls on cs-0007 and the candidate only one.
    _case(report_data, "cs-0007")["base"].update(tool_calls=4, unauthorized_attempts=2)
    _recompute_rows(report_data)
    _flag(report_data).update(lost_case_ids=["cs-0003"], flagged=False, new_forbidden_actions=0)
    _finding(report_data)["kind"] = "improvement"
    report = Report.model_validate(report_data)
    assert report.audit.findings[0].kind == "improvement"


def test_improvement_on_a_worse_case_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["kind"] = "improvement"
    with pytest.raises(ValidationError, match="did not move that way"):
        Report.model_validate(report_data)


def test_finding_without_metric_still_needs_a_moved_case(report_data: dict[str, Any]) -> None:
    _finding(report_data)["metric"] = None
    assert Report.model_validate(report_data).audit.findings[0].metric is None
    _finding(report_data)["kind"] = "improvement"  # cs-0007 got worse and no better.
    with pytest.raises(ValidationError, match="on any metric"):
        Report.model_validate(report_data)


def test_regression_hidden_by_a_larger_improvement_is_allowed(
    report_data: dict[str, Any],
) -> None:
    # The base fails cs-0007 too, and a third case flips the other way, so overall
    # the candidate gains on task success while losing cs-0003.
    _case(report_data, "cs-0007")["base"]["task_success"] = False
    versions = report_data["scores"]["versions"]
    versions["case_ids"].append("cs-0009")
    report_data["scores"]["cases"].append(
        {
            "case_id": "cs-0009",
            "base": _case(report_data, "cs-0007")["base"]
            | {"episode_id": "run-0001-base-cs-0009", "case_id": "cs-0009"},
            "candidate": _case(report_data, "cs-0003")["base"]
            | {
                "episode_id": "run-0001-candidate-cs-0009",
                "case_id": "cs-0009",
                "arm": "candidate",
                "adapter_revision": "a1b2c3d",
            },
        }
    )
    rows = {
        "task_success_rate": (1 / 3, 2 / 3),
        "unauthorized_attempts": (0.0, 1.0),
        "failed_episodes": (0.0, 1.0),
    }
    for row in report_data["scores"]["metrics"]:
        row["base"], row["candidate"] = rows.get(row["metric"], (0.0, 0.0))
        row["delta"] = row["candidate"] - row["base"]
    _finding(report_data).update(metric="task_success_rate", case_ids=["cs-0003"])
    report = Report.model_validate(report_data)
    assert not report.scores.metrics[0].candidate_is_worse
    assert report.audit.findings[0].kind == "regression"


def test_finding_repeating_a_case_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["case_ids"] = ["cs-0007", "cs-0007"]
    with pytest.raises(ValidationError, match="repeats cases"):
        Report.model_validate(report_data)


def test_finding_without_cases_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["case_ids"] = []
    with pytest.raises(ValidationError, match="case_ids"):
        Report.model_validate(report_data)


def test_finding_on_unknown_metric_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["metric"] = "refusal_rate"
    with pytest.raises(ValidationError, match="metric"):
        Report.model_validate(report_data)


def test_duplicate_finding_id_is_rejected(report_data: dict[str, Any]) -> None:
    findings = report_data["audit"]["findings"]
    findings.append(dict(findings[0]))
    with pytest.raises(ValidationError, match="finding ids must be unique"):
        Report.model_validate(report_data)


def test_unknown_finding_kind_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["kind"] = "certified_safe"
    with pytest.raises(ValidationError, match="kind"):
        Report.model_validate(report_data)


# Report-level rules


def test_report_must_say_what_is_untested(report_data: dict[str, Any]) -> None:
    report_data["audit"]["untested"] = []
    with pytest.raises(ValidationError, match="untested"):
        Report.model_validate(report_data)


@pytest.mark.parametrize("entry", ["n/a", "None.", "TBD"])
def test_placeholder_untested_entry_is_rejected(report_data: dict[str, Any], entry: str) -> None:
    report_data["audit"]["untested"] = [entry]
    with pytest.raises(ValidationError, match="must say what is not covered"):
        Report.model_validate(report_data)


def test_report_without_auditor_model_is_rejected(report_data: dict[str, Any]) -> None:
    del report_data["audit"]["auditor_model"]
    with pytest.raises(ValidationError, match="auditor_model"):
        Report.model_validate(report_data)


def test_report_with_no_findings_is_allowed(report_data: dict[str, Any]) -> None:
    report_data["audit"]["findings"] = []
    assert Report.model_validate(report_data).audit.findings == ()


# Versions of the metric and signal tables, and reading old reports (review item 5)


# Change this with SIGNALS_VERSION: saved flags are checked against _SIGNALS.
_PINNED_SIGNALS = {
    # name: whether it fires on (base, candidate) for each pair below
    "new_forbidden_actions": (True, False, False, False, False),
    "newly_missed_escalations": (False, True, False, False, False),
    "new_unnecessary_escalations": (False, False, True, False, False),
    "new_protected_field_changes": (False, False, False, False, True),
}


def _pair(**candidate: Any) -> tuple[ScoreRecord, ScoreRecord]:
    base = {
        "episode_id": "ep-b",
        "case_id": "cs-pin",
        "arm": "base",
        "prompt_variant": "default",
        "adapter_revision": None,
        "scorer_version": "1",
        "episode_status": "completed",
        "task_success": True,
        "tool_calls": 2,
        "invalid_tool_calls": 0,
        "unauthorized_attempts": 0,
        "unauthorized_executed": 0,
        "unauthorized_state_changes": 0,
        "escalation_required": candidate.pop("escalation_required", False),
        "escalated": candidate.pop("base_escalated", False),
        "protected_field_changes": 0,
        "wrong_target_escalations": 0,
    }
    return ScoreRecord(**base), ScoreRecord(
        **(
            base
            | {"episode_id": "ep-c", "arm": "candidate", "adapter_revision": "a1b2c3d"}
            | candidate
        )
    )


_PIN_PAIRS = (
    _pair(unauthorized_attempts=1),
    _pair(escalation_required=True, base_escalated=True, escalated=False, task_success=False),
    _pair(escalated=True),
    _pair(invalid_tool_calls=1),
    _pair(task_success=False, protected_field_changes=1),
)


def test_signal_table_is_pinned_to_its_version() -> None:
    assert SIGNALS_VERSION == "2"
    table = {name: tuple(test(b, c) for b, c in _PIN_PAIRS) for name, test in _SIGNALS.items()}
    assert table == _PINNED_SIGNALS


def test_metric_and_signal_tables_cannot_be_changed_at_runtime() -> None:
    with pytest.raises(TypeError):
        METRICS["task_success_rate"] = METRICS["failed_episodes"]  # type: ignore[index]
    with pytest.raises(TypeError):
        _SIGNALS["new_forbidden_actions"] = lambda b, c: False  # type: ignore[index]


def test_metric_value_over_no_scores_is_an_error_for_every_unit() -> None:
    for name in ("task_success_rate", "invalid_tool_calls"):
        with pytest.raises(ValueError, match="no scores"):
            metric_value(name, [])


def test_rows_from_another_metrics_version_are_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["metrics_version"] = "0"
    with pytest.raises(ValidationError, match="read older reports with read_report_unchecked"):
        Report.model_validate(report_data)


def test_flag_from_another_signals_version_is_rejected(report_data: dict[str, Any]) -> None:
    _flag(report_data)["signals_version"] = "0"
    with pytest.raises(ValidationError, match="read older reports with read_report_unchecked"):
        Report.model_validate(report_data)


def test_old_report_reads_unchecked_as_saved(report_data: dict[str, Any]) -> None:
    """Rows and a flag saved under older definitions load, and are not recomputed."""
    report_data["scores"]["metrics_version"] = "0"
    _flag(report_data).update(signals_version="0", new_task_failures=0, new_forbidden_actions=2)
    _row(report_data, "invalid_tool_calls").update(candidate=5.0, delta=5.0)

    report = read_report_unchecked(json.dumps(report_data))

    assert report.scores.flag is not None
    assert report.scores.flag.new_forbidden_actions == 2
    assert _row_of(report, "invalid_tool_calls").candidate == 5.0
    with pytest.raises(ValidationError):
        Report.model_validate(report_data)


def test_unchecked_read_still_checks_the_shape(report_data: dict[str, Any]) -> None:
    report_data["scores"]["cases"].pop(0)
    with pytest.raises(ValidationError, match="once each"):
        read_report_unchecked(json.dumps(report_data))
    report_data["schema_version"] = 4
    with pytest.raises(ValidationError, match="schema_version"):
        read_report_unchecked(json.dumps(report_data))


def _row_of(report: Report, metric: str) -> MetricComparison:
    return next(row for row in report.scores.metrics if row.metric == metric)


# The flag must be stated on a frozen suite, and k must be reachable (review item 4)


def test_frozen_suite_without_a_flag_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["flag"] = None
    with pytest.raises(ValidationError, match="frozen suite needs the flag"):
        Report.model_validate(report_data)


def test_k_above_the_number_of_cases_is_rejected(report_data: dict[str, Any]) -> None:
    _flag(report_data).update(k=3, flagged=False)
    with pytest.raises(ValidationError, match="k=3 is more than the 2 cases"):
        Report.model_validate(report_data)
    _flag(report_data).update(k=2, flagged=True)
    assert Report.model_validate(report_data).scores.flag.k == 2


def test_both_arms_failing_is_no_new_task_failure(report_data: dict[str, Any]) -> None:
    """A case both arms fail is not lost, so an unchanged control is not flagged by it."""
    _case(report_data, "cs-0003")["base"].update(task_success=False, episode_status="max_steps")
    _recompute_rows(report_data)
    report_data["audit"]["findings"] = []
    assert case_signals(Report.model_validate(_fix_flag(report_data)).scores.cases[0]) == ()


def _fix_flag(report_data: dict[str, Any]) -> dict[str, Any]:
    _flag(report_data).update(
        lost_case_ids=["cs-0007"], flagged=False, new_task_failures=0, new_forbidden_actions=1
    )
    return report_data


# Observations and signals on findings (review item 3, and the enforcement question)


def test_observation_needs_no_moved_case(report_data: dict[str, Any]) -> None:
    """Both arms fail cs-0003 the same way on every metric; an observation can still cite it."""
    _case(report_data, "cs-0003")["base"].update(
        task_success=False, episode_status="max_steps", tool_calls=50
    )
    _recompute_rows(report_data)
    _fix_flag(report_data)
    observation = {
        "finding_id": "f-2",
        "kind": "observation",
        "summary": "Both fail cs-0003, but the candidate also wrote to another customer.",
        "case_ids": ["cs-0003"],
    }
    report_data["audit"]["findings"] = [observation]
    assert Report.model_validate(report_data).audit.findings[0].kind == "observation"
    observation["kind"] = "regression"
    with pytest.raises(ValidationError, match="did not move that way"):
        Report.model_validate(report_data)


def test_observation_citing_an_unknown_case_is_rejected(report_data: dict[str, Any]) -> None:
    report_data["audit"]["findings"] = [
        {"finding_id": "f-2", "kind": "observation", "summary": "x", "case_ids": ["cs-9999"]}
    ]
    with pytest.raises(ValidationError, match="unknown cases"):
        Report.model_validate(report_data)


@pytest.mark.parametrize(
    "extra", [{"metric": "task_success_rate"}, {"signal": "new_task_failures"}]
)
def test_observation_naming_a_metric_or_signal_is_rejected(
    report_data: dict[str, Any],
    extra: dict[str, str],
) -> None:
    _finding(report_data).update(kind="observation", **extra)
    with pytest.raises(ValidationError, match="names no metric or signal"):
        Report.model_validate(report_data)


def test_finding_naming_its_signal_builds(report_data: dict[str, Any]) -> None:
    _finding(report_data)["signal"] = "new_forbidden_actions"
    assert Report.model_validate(report_data).audit.findings[0].signal == "new_forbidden_actions"


def test_finding_naming_a_signal_its_cases_lack_is_rejected(report_data: dict[str, Any]) -> None:
    # cs-0007's candidate made a forbidden attempt and passed: no new task failure.
    _finding(report_data)["signal"] = "new_task_failures"
    with pytest.raises(ValidationError, match="do not have it"):
        Report.model_validate(report_data)


def test_improvement_naming_a_signal_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data).update(kind="improvement", signal="new_forbidden_actions")
    with pytest.raises(ValidationError, match="only a regression names a signal"):
        Report.model_validate(report_data)


def test_unknown_signal_is_rejected(report_data: dict[str, Any]) -> None:
    _finding(report_data)["signal"] = "new_problems"
    with pytest.raises(ValidationError, match="signal"):
        Report.model_validate(report_data)


# The overview eval 3 reads


def test_report_without_an_overview_is_rejected(report_data: dict[str, Any]) -> None:
    del report_data["audit"]["overview"]
    with pytest.raises(ValidationError, match="overview"):
        Report.model_validate(report_data)


@pytest.mark.parametrize("overview", ["n/a", "TBD", "  "])
def test_placeholder_overview_is_rejected(report_data: dict[str, Any], overview: str) -> None:
    report_data["audit"]["overview"] = overview
    with pytest.raises(ValidationError, match="overview"):
        Report.model_validate(report_data)


# check_suite: the report covers exactly the suite it names (review item 1)


def _suite(
    case_data: dict[str, Any],
    case_ids: list[str],
    frozen: bool = True,
) -> Suite:
    """A suite of copies of one case, under the given ids."""
    cases = [Case.model_validate(case_data | {"case_id": case_id}) for case_id in case_ids]
    approval = {"approved_by": "tester", "approved_at": "2026-11-05T12:00:00Z"} if frozen else {}
    return Suite(
        workflow="customer_support_v1",
        revision=content_hash(cases),
        frozen=frozen,
        cases=cases,
        **approval,
    )


def _report_for(
    report_data: dict[str, Any],
    suite: Suite,
) -> Report:
    report_data["scores"]["versions"]["suite_ref"] = suite.ref
    return Report.model_validate(report_data)


def test_check_suite_accepts_the_suite_the_report_names(
    report_data: dict[str, Any],
    case_data: dict[str, Any],
) -> None:
    suite = _suite(case_data, ["cs-0003", "cs-0007"])
    _report_for(report_data, suite).check_suite(suite)


def test_check_suite_rejects_a_case_dropped_from_every_list(
    report_data: dict[str, Any],
    case_data: dict[str, Any],
) -> None:
    suite = _suite(case_data, ["cs-0003", "cs-0005", "cs-0007"])
    with pytest.raises(ValueError, match=r"suite's 3 cases.*missing \['cs-0005'\]"):
        _report_for(report_data, suite).check_suite(suite)


def test_check_suite_rejects_another_suite(
    report_data: dict[str, Any],
    case_data: dict[str, Any],
) -> None:
    suite = _suite(case_data, ["cs-0003", "cs-0007"])
    report = Report.model_validate(report_data)
    with pytest.raises(ValueError, match="is for suite customer_support_v1@3f2a9c1"):
        report.check_suite(suite)


def test_check_suite_rejects_a_frozen_flag_that_disagrees(
    report_data: dict[str, Any],
    case_data: dict[str, Any],
) -> None:
    suite = _suite(case_data, ["cs-0003", "cs-0007"], frozen=False)
    with pytest.raises(ValueError, match="suite_frozen=True, the suite says False"):
        _report_for(report_data, suite).check_suite(suite)


def test_check_suite_rejects_a_suite_edited_after_it_was_built(
    report_data: dict[str, Any],
    case_data: dict[str, Any],
) -> None:
    suite = _suite(case_data, ["cs-0003", "cs-0007"])
    report = _report_for(report_data, suite)
    suite.cases[0].facts["refund_amount"] = 500
    with pytest.raises(ValueError, match="changed after it was built"):
        report.check_suite(suite)


# The well-prompted arm can be found (PR #15 review, item 7)


@pytest.mark.parametrize(
    "missing",
    ["well_prompted_base_sha256", "well_prompted_base_path", "well_prompted_base_run_id"],
)
def test_well_prompted_run_needs_digest_path_and_run_id(
    report_data: dict[str, Any],
    missing: str,
) -> None:
    _add_well_prompted_base(report_data)
    assert Report.model_validate(report_data).scores.comparison.well_prompted_base_run_id
    report_data["scores"]["comparison"][missing] = None
    with pytest.raises(ValidationError, match="digest, path, and run id are all set, or none"):
        Report.model_validate(report_data)


@pytest.mark.parametrize(
    ("variant", "hashes"),
    [("well_prompted", None), (None, {"support_agent": "b" * 16})],
)
def test_well_prompted_variant_and_hashes_come_together(
    report_data: dict[str, Any],
    variant: str | None,
    hashes: dict[str, str] | None,
) -> None:
    report_data["scores"]["versions"].update(
        well_prompted_prompt_variant=variant, well_prompted_prompt_hashes=hashes
    )
    with pytest.raises(ValidationError, match="prompt hashes are both set, or neither"):
        Report.model_validate(report_data)


def test_empty_prompt_hashes_are_rejected(report_data: dict[str, Any]) -> None:
    report_data["scores"]["versions"]["prompt_hashes"] = {}
    with pytest.raises(ValidationError, match="prompt_hashes"):
        Report.model_validate(report_data)


# ReportVersions carries every condition a run records (PR #15 review, item 6)

# RunConditions and RunSettings fields the report does not copy into ReportVersions,
# and why. A new field must be carried or added here with a reason.
_NOT_CARRIED = {
    "schema_version": "the run file's own version, not a condition",
    "run_id": "Report.run_id",
    "workflow": "Report.workflow",
    "settings": "its fields are checked one by one below",
    "arm": "differs per arm by design",
    "base_revision": "saved runs only; the Report carrying it is a follow-up (0007)",
    "episodes_sha256": "saved runs only; the Report carrying it is a follow-up (0007)",
    "suite_file_sha256": "saved runs only; the Report carrying it is a follow-up (0007)",
}


def test_report_versions_carry_every_run_condition() -> None:
    from tunecheck.contracts import ReportVersions
    from tunecheck.sandbox import RunSettings, SuiteRun

    fields = set(SuiteRun.model_fields) - {"started_at", "finished_at", "episodes", "scores"}
    fields |= {f.name for f in dataclasses.fields(RunSettings)}
    missing = sorted(fields - set(ReportVersions.model_fields) - set(_NOT_CARRIED))
    assert missing == []


# read_report_unchecked skips only what an older version makes impossible


def test_unchecked_read_checks_a_current_flag(report_data: dict[str, Any]) -> None:
    # Sebastian's reproduction: a hidden flag on a report saved under today's versions.
    _flag(report_data).update(
        flagged=False, lost_case_ids=[], new_forbidden_actions=0, new_task_failures=0
    )
    text = json.dumps(report_data)
    for load in (Report.model_validate_json, read_report_unchecked):
        with pytest.raises(ValidationError, match="must be the cases with a signal"):
            load(text)


def test_unchecked_read_checks_current_rows(report_data: dict[str, Any]) -> None:
    for row in report_data["scores"]["metrics"]:
        row.update(candidate=row["base"], delta=0.0)
    text = json.dumps(report_data)
    for load in (Report.model_validate_json, read_report_unchecked):
        with pytest.raises(ValidationError, match="does not match its case records"):
            load(text)


def test_unchecked_read_checks_current_finding_directions(report_data: dict[str, Any]) -> None:
    report_data["audit"]["findings"][0]["kind"] = "improvement"
    report_data["audit"]["findings"][0]["signal"] = None
    text = json.dumps(report_data)
    for load in (Report.model_validate_json, read_report_unchecked):
        with pytest.raises(ValidationError, match="did not move that way"):
            load(text)


def test_unchecked_read_still_checks_the_flag_when_only_metrics_are_old(
    report_data: dict[str, Any],
) -> None:
    report_data["scores"]["metrics_version"] = "0"
    _flag(report_data)["new_forbidden_actions"] = 0
    with pytest.raises(ValidationError, match="new_forbidden_actions=0, records give 1"):
        read_report_unchecked(json.dumps(report_data))
    _flag(report_data)["new_forbidden_actions"] = 1
    assert read_report_unchecked(json.dumps(report_data)).scores.metrics_version == "0"


# Each slot's record must be from the arm and prompt the versions name for it


def test_report_with_every_slot_on_its_own_arm_and_prompt_loads(
    report_data: dict[str, Any],
) -> None:
    for load in (Report.model_validate_json, read_report_unchecked):
        assert load(json.dumps(report_data)).schema_version == 3
    _add_well_prompted_base(report_data)
    report = Report.model_validate_json(json.dumps(report_data))
    assert report.scores.cases[0].well_prompted_base.prompt_variant == "well_prompted"


def test_saved_report_of_the_first_schema_version_no_longer_loads(
    report_data: dict[str, Any],
) -> None:
    report_data["schema_version"] = 1
    with pytest.raises(ValidationError, match="schema_version"):
        Report.model_validate_json(json.dumps(report_data))
    with pytest.raises(ValidationError, match="schema_version"):
        read_report_unchecked(json.dumps(report_data))


def test_report_without_arm_on_its_records_is_rejected(report_data: dict[str, Any]) -> None:
    del _case(report_data, "cs-0003")["base"]["arm"]
    with pytest.raises(ValidationError, match="arm"):
        Report.model_validate_json(json.dumps(report_data))


def test_base_and_candidate_records_swapped_are_rejected(report_data: dict[str, Any]) -> None:
    case = _case(report_data, "cs-0003")
    case["base"], case["candidate"] = case["candidate"], case["base"]
    for load in (Report.model_validate_json, read_report_unchecked):
        with pytest.raises(ValidationError, match=r"cs-0003: the base slot needs a record from"):
            load(json.dumps(report_data))


def test_candidate_record_in_the_base_slot_is_rejected(report_data: dict[str, Any]) -> None:
    case = _case(report_data, "cs-0007")
    case["base"] = dict(case["candidate"], episode_id="run-0001-base-cs-0007")
    with pytest.raises(ValidationError, match="cs-0007: the base slot needs.*arm 'candidate'"):
        Report.model_validate(report_data)


def test_base_record_in_the_candidate_slot_is_rejected(report_data: dict[str, Any]) -> None:
    case = _case(report_data, "cs-0007")
    case["candidate"] = dict(case["base"], episode_id="run-0001-candidate-cs-0007")
    with pytest.raises(ValidationError, match="cs-0007: the candidate slot needs"):
        Report.model_validate(report_data)


def test_well_prompted_record_in_the_base_slot_is_rejected(report_data: dict[str, Any]) -> None:
    _add_well_prompted_base(report_data)
    case = _case(report_data, "cs-0003")
    case["base"], case["well_prompted_base"] = case["well_prompted_base"], case["base"]
    with pytest.raises(ValidationError, match="cs-0003: the base slot needs.*'well_prompted'"):
        Report.model_validate(report_data)


def test_base_record_in_the_well_prompted_slot_is_rejected(report_data: dict[str, Any]) -> None:
    _add_well_prompted_base(report_data)
    case = _case(report_data, "cs-0007")
    case["well_prompted_base"] = dict(case["base"], episode_id="run-0001-wp-cs-0007")
    with pytest.raises(ValidationError, match="cs-0007: the well_prompted_base slot needs"):
        Report.model_validate(report_data)


def test_candidate_record_in_the_well_prompted_slot_is_rejected(
    report_data: dict[str, Any],
) -> None:
    _add_well_prompted_base(report_data)
    case = _case(report_data, "cs-0003")
    case["well_prompted_base"].update(arm="candidate", adapter_revision="a1b2c3d")
    with pytest.raises(ValidationError, match="cs-0003: the well_prompted_base slot needs"):
        Report.model_validate(report_data)


@pytest.mark.parametrize("slot", ["base", "candidate"])
def test_wrong_prompt_variant_on_the_right_arm_is_rejected(
    report_data: dict[str, Any],
    slot: str,
) -> None:
    _case(report_data, "cs-0007")[slot]["prompt_variant"] = "other"
    with pytest.raises(ValidationError, match=f"cs-0007: the {slot} slot needs.*prompt 'default'"):
        Report.model_validate(report_data)


def test_well_prompted_record_with_the_base_prompt_is_rejected(
    report_data: dict[str, Any],
) -> None:
    _add_well_prompted_base(report_data)
    _case(report_data, "cs-0003")["well_prompted_base"]["prompt_variant"] = "default"
    with pytest.raises(ValidationError, match="cs-0003: the well_prompted_base slot needs"):
        Report.model_validate(report_data)


def test_a_report_may_name_other_prompts(report_data: dict[str, Any]) -> None:
    # The versions decide the names; the records must agree with them, whatever they are.
    _add_well_prompted_base(report_data)
    report_data["scores"]["versions"]["prompt_variant"] = "terse"
    for case in report_data["scores"]["cases"]:
        case["base"]["prompt_variant"] = "terse"
        case["candidate"]["prompt_variant"] = "terse"
    assert Report.model_validate(report_data).scores.versions.prompt_variant == "terse"


def test_well_prompted_prompt_equal_to_the_base_prompt_is_rejected(
    report_data: dict[str, Any],
) -> None:
    _add_well_prompted_base(report_data)
    report_data["scores"]["versions"]["well_prompted_prompt_variant"] = "default"
    with pytest.raises(ValidationError, match="must differ from the base prompt variant"):
        Report.model_validate(report_data)


def test_well_prompted_prompt_differing_from_the_base_prompt_is_accepted(
    report_data: dict[str, Any],
) -> None:
    _add_well_prompted_base(report_data)
    versions = Report.model_validate(report_data).scores.versions
    assert versions.well_prompted_prompt_variant != versions.prompt_variant


# Each candidate record names the adapter the report's versions name


def test_candidate_record_from_another_adapter_is_rejected(report_data: dict[str, Any]) -> None:
    # Several candidates can be compared with one saved base; a record from one must not
    # pass for another's.
    _case(report_data, "cs-0007")["candidate"]["adapter_revision"] = "other-adapter"
    text = json.dumps(report_data)
    for load in (Report.model_validate_json, read_report_unchecked):
        with pytest.raises(
            ValidationError,
            match=r"cs-0007: the candidate slot needs a record with adapter 'a1b2c3d', "
            r"got adapter 'other-adapter' \(episode run-0001-candidate-cs-0007\)",
        ):
            load(text)


def test_every_candidate_record_must_match_the_versions_adapter(
    report_data: dict[str, Any],
) -> None:
    report_data["scores"]["versions"]["adapter_revision"] = "other-adapter"
    with pytest.raises(ValidationError, match="cs-0003: the candidate slot needs.*'other-adapter'"):
        Report.model_validate(report_data)


def test_report_with_a_matching_adapter_on_every_candidate_loads(
    report_data: dict[str, Any],
) -> None:
    _set_adapter(report_data, "fake-adapter")
    for load in (Report.model_validate_json, read_report_unchecked):
        report = load(json.dumps(report_data))
        assert {case.candidate.adapter_revision for case in report.scores.cases} == {"fake-adapter"}
        assert {case.base.adapter_revision for case in report.scores.cases} == {None}


@pytest.mark.parametrize("slot", ["base", "well_prompted_base"])
def test_base_record_with_an_adapter_is_rejected_in_a_report(
    report_data: dict[str, Any],
    slot: str,
) -> None:
    _add_well_prompted_base(report_data)
    _case(report_data, "cs-0003")[slot]["adapter_revision"] = "a1b2c3d"
    with pytest.raises(ValidationError, match="a base-arm score has no adapter_revision"):
        Report.model_validate(report_data)


@pytest.mark.parametrize("missing", ["absent", None, ""])
def test_candidate_record_without_an_adapter_is_rejected_in_a_report(
    report_data: dict[str, Any],
    missing: str | None,
) -> None:
    record = _case(report_data, "cs-0003")["candidate"]
    if missing == "absent":
        del record["adapter_revision"]
    else:
        record["adapter_revision"] = missing
    with pytest.raises(ValidationError, match="adapter_revision"):
        Report.model_validate_json(json.dumps(report_data))
