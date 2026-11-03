"""A Report builds from a real Sandbox comparison, and its checks hold on real data (review item 6).

The builder here is a minimal test helper, not Audit's: it copies what
Sandbox recorded into the contract, so these tests check the contract fits
Sandbox's output, not how Audit summarizes it.
"""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError

from tunecheck.contracts import METRICS, Report, metric_value
from tunecheck.sandbox import (
    Comparison,
    load_comparison,
    load_draft_suite,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox.fakes import fake_comparison


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _report_data(
    comparison: Comparison,
    out_dir: Path,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Copy a saved comparison into Report data, with the given findings."""
    base, candidate = comparison.base, comparison.candidate
    settings = candidate.settings
    metrics = []
    for name in METRICS:
        b, c = metric_value(name, base.scores), metric_value(name, candidate.scores)
        metrics.append({"metric": name, "base": b, "candidate": c, "delta": c - b})
    return {
        "report_id": f"rp-{base.run_id}",
        "run_id": base.run_id,
        "workflow": base.workflow,
        "created_at": datetime.now(UTC),
        "scores": {
            "versions": {
                "base_model": settings.base_model,
                "candidate_source": "imported",
                "adapter_revision": settings.adapter_revision,
                "dataset_revision": None,
                "suite_ref": base.suite_ref,
                "suite_frozen": base.suite_frozen,
                "case_ids": base.case_ids,
                "workflow_hash": base.workflow_hash,
                "seed_state_hash": base.seed_state_hash,
                "scorer_version": base.scorer_version,
                "expected_versions": base.expected_versions,
                "prompt_variant": settings.prompt_variant,
                "well_prompted_prompt_variant": None,
                "max_turns": base.max_turns,
                "max_tool_calls": base.max_tool_calls,
                "config_revision": None,
                "runtime": settings.runtime,
                "precision": settings.precision,
                "thinking_mode": settings.thinking_mode,
                "seed": settings.seed,
            },
            "comparison": {
                "path": str(out_dir),
                "base_sha256": _sha256(out_dir / "base.json"),
                "candidate_sha256": _sha256(out_dir / "candidate.json"),
            },
            "metrics_computed_by": "tests.contracts.test_report_from_comparison",
            "flag": None,
            "cases": [
                {"case_id": case_id, "base": b, "candidate": c}
                for case_id, b, c in comparison.pairs()
            ],
            "metrics": metrics,
        },
        "audit": {
            "auditor_model": "none",
            "findings": findings,
            "untested": ["Workflows 2-5"],
        },
    }


def _saved(
    tmp_path: Path,
    kind: Literal["regressed", "unchanged"],
) -> tuple[Comparison, Path]:
    """Save a fake comparison, then load it back the checked way, as Audit will."""
    out_dir = tmp_path / kind
    fake_comparison(kind, run_id=f"fake-{kind}", out_dir=out_dir)
    config = load_workflow("customer_support_v1")
    suite = load_draft_suite("customer_support_v1")
    return load_comparison(out_dir, config, suite, load_seed_state(config)), out_dir


def _cases_where(
    comparison: Comparison,
    worse: bool,
) -> list[str]:
    """Cases where the candidate lost (worse=True) or kept (worse=False) task success."""
    return [
        case_id
        for case_id, b, c in comparison.pairs()
        if (b.task_success and not c.task_success) == worse
    ]


def test_report_builds_from_a_regressed_comparison(tmp_path: Path) -> None:
    comparison, out_dir = _saved(tmp_path, "regressed")
    lost = _cases_where(comparison, worse=True)
    finding = {
        "finding_id": "f-1",
        "kind": "regression",
        "metric": "task_success_rate",
        "summary": "The candidate fails cases the base passes.",
        "case_ids": lost,
    }
    report = Report.model_validate(_report_data(comparison, out_dir, [finding]))
    assert report.scores.n_cases == 25
    assert report.scores.metrics[0].candidate_is_worse
    assert Report.model_validate_json(report.model_dump_json()) == report


def test_report_builds_from_an_unchanged_comparison(tmp_path: Path) -> None:
    comparison, out_dir = _saved(tmp_path, "unchanged")
    report = Report.model_validate(_report_data(comparison, out_dir, []))
    assert all(row.delta == 0 for row in report.scores.metrics)
    assert report.scores.failed_episode_ids == ()


def test_regression_citing_a_case_both_arms_passed_is_rejected(tmp_path: Path) -> None:
    comparison, out_dir = _saved(tmp_path, "regressed")
    kept = _cases_where(comparison, worse=False)[0]
    finding = {
        "finding_id": "f-1",
        "kind": "regression",
        "metric": "task_success_rate",
        "summary": "Made up.",
        "case_ids": [kept],
    }
    with pytest.raises(ValidationError, match="did not move that way"):
        Report.model_validate(_report_data(comparison, out_dir, [finding]))


def test_any_regression_on_an_unchanged_comparison_is_rejected(tmp_path: Path) -> None:
    comparison, out_dir = _saved(tmp_path, "unchanged")
    finding = {
        "finding_id": "f-1",
        "kind": "regression",
        "summary": "Made up.",
        "case_ids": [comparison.base.case_ids[0]],
    }
    with pytest.raises(ValidationError, match="on any metric"):
        Report.model_validate(_report_data(comparison, out_dir, [finding]))


def test_dropping_a_failed_case_from_a_real_comparison_is_rejected(tmp_path: Path) -> None:
    comparison, out_dir = _saved(tmp_path, "regressed")
    data = _report_data(comparison, out_dir, [])
    lost = _cases_where(comparison, worse=True)[0]
    data["scores"]["cases"] = [c for c in data["scores"]["cases"] if c["case_id"] != lost]
    with pytest.raises(ValidationError, match="once each"):
        Report.model_validate(data)
