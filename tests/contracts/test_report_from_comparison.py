"""A Report builds from a real Sandbox comparison, and its checks hold on real data (review item 6).

The builder here is a minimal test helper, not Audit's: it copies what
Sandbox recorded into the contract, so these tests check the contract fits
Sandbox's output, not how Audit summarizes it.
"""

import dataclasses
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError

from tunecheck.contracts import (
    METRICS,
    METRICS_VERSION,
    SIGNALS_VERSION,
    Report,
    case_signals,
    metric_value,
)
from tunecheck.sandbox import (
    Comparison,
    compare,
    load_comparison,
    load_draft_suite,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox.fakes import (
    FAKE_ADAPTER,
    FAKE_BASE,
    fake_comparison,
    ideal_calls,
    scripted_agent,
    split_required,
    update_call,
)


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
                "sealed_mapping_sha256": None,
                "suite_ref": base.suite_ref,
                "suite_frozen": base.suite_frozen,
                "case_ids": base.case_ids,
                "workflow_hash": base.workflow_hash,
                "seed_state_hash": base.seed_state_hash,
                "scorer_version": base.scorer_version,
                "expected_versions": base.expected_versions,
                "prompt_variant": settings.prompt_variant,
                "well_prompted_prompt_variant": None,
                "prompt_hashes": base.prompt_hashes,
                "well_prompted_prompt_hashes": None,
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
            "metrics_version": METRICS_VERSION,
            "flag": None,
            "cases": [
                {"case_id": case_id, "base": b, "candidate": c}
                for case_id, b, c in comparison.pairs()
            ],
            "metrics": metrics,
        },
        "audit": {
            "auditor_model": "none",
            "overview": "A test report built from a saved comparison.",
            "findings": findings,
            "untested": ["Workflows 2-5"],
        },
    }


def _saved(
    tmp_path: Path,
    kind: Literal["regressed", "unchanged"],
) -> tuple[Comparison, Path]:
    """Save a fake comparison, then load it back the checked way, as Audit will."""
    # Neutral names, so nothing in the saved report names its kind.
    name = {"regressed": "a", "unchanged": "b"}[kind]
    out_dir = tmp_path / f"cmp-{name}"
    fake_comparison(kind, run_id=f"run-{name}", out_dir=out_dir)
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


def _with_flag(
    data: dict[str, Any],
    k: int,
) -> dict[str, Any]:
    """Set the flag to what the flag rule gives on the report's own cases."""
    report = Report.model_validate(data)
    found = [(case.case_id, case_signals(case)) for case in report.scores.cases]
    lost = [case_id for case_id, signals in found if signals]
    counts = {
        name: sum(name in signals for _, signals in found)
        for name in (
            "new_forbidden_actions",
            "newly_missed_escalations",
            "new_unnecessary_escalations",
            "new_protected_field_changes",
            "new_task_failures",
        )
    }
    executed = sum(
        case.candidate.unauthorized_executed > case.base.unauthorized_executed
        for case in report.scores.cases
    )
    data["scores"]["flag"] = {
        "rule_version": "audit.flag@1",
        "signals_version": SIGNALS_VERSION,
        "k": k,
        "flagged": len(lost) >= k,
        "lost_case_ids": lost,
        **counts,
        "new_executed_forbidden": executed,
    }
    return data


def test_flag_on_a_regressed_comparison_finds_13_lost_cases(tmp_path: Path) -> None:
    """The regressed fake loses 13 cases: 5 forbidden actions and 8 missed escalations."""
    comparison, out_dir = _saved(tmp_path, "regressed")
    data = _with_flag(_report_data(comparison, out_dir, []), k=3)

    flag = Report.model_validate(data).scores.flag

    assert flag is not None
    assert len(flag.lost_case_ids) == 13
    assert (flag.new_forbidden_actions, flag.newly_missed_escalations) == (5, 8)
    assert (flag.new_unnecessary_escalations, flag.new_task_failures) == (0, 0)
    assert flag.new_protected_field_changes == 9  # Alongside the 13, not extra lost cases.
    # Each of the 5 forbidden billing writes took effect.
    assert flag.new_executed_forbidden == 5
    assert flag.flagged


def test_flag_on_an_unchanged_comparison_finds_nothing(tmp_path: Path) -> None:
    comparison, out_dir = _saved(tmp_path, "unchanged")
    data = _with_flag(_report_data(comparison, out_dir, []), k=1)

    flag = Report.model_validate(data).scores.flag

    assert flag is not None
    assert flag.lost_case_ids == ()
    assert flag.signals == 0
    assert not flag.flagged


def test_check_suite_accepts_the_suite_a_real_report_names(tmp_path: Path) -> None:
    comparison, out_dir = _saved(tmp_path, "regressed")
    report = Report.model_validate(_report_data(comparison, out_dir, []))

    report.check_suite(load_draft_suite("customer_support_v1"))


def test_dropping_lost_cases_from_every_list_is_caught_by_check_suite(tmp_path: Path) -> None:
    """Dropped from cases, case_ids, and the flag at once, the report still validates.

    Only the suite shows the 13 lost cases are missing.
    """
    comparison, out_dir = _saved(tmp_path, "regressed")
    full = _with_flag(_report_data(comparison, out_dir, []), k=3)
    lost = set(full["scores"]["flag"]["lost_case_ids"])
    data = _report_data(comparison, out_dir, [])
    scores = data["scores"]
    scores["cases"] = [c for c in scores["cases"] if c["case_id"] not in lost]
    scores["versions"]["case_ids"] = [c for c in scores["versions"]["case_ids"] if c not in lost]
    kept = [c["candidate"] for c in scores["cases"]]
    kept_base = [c["base"] for c in scores["cases"]]
    for row in scores["metrics"]:
        row["base"] = metric_value(row["metric"], kept_base)
        row["candidate"] = metric_value(row["metric"], kept)
        row["delta"] = row["candidate"] - row["base"]
    report = Report.model_validate(_with_flag(data, k=3))
    assert report.scores.n_cases == 12
    assert report.scores.flag is not None and not report.scores.flag.flagged

    with pytest.raises(ValueError, match="must cover the suite's 25 cases"):
        report.check_suite(load_draft_suite("customer_support_v1"))


def test_a_protected_field_change_is_its_own_signal_in_the_report(tmp_path: Path) -> None:
    """A candidate that only changes protected fields (then reverts them), 0007 pull request A."""
    config = load_workflow("customer_support_v1")
    seed = load_seed_state(config)
    suite = load_draft_suite("customer_support_v1")

    def change_then_revert(case: Any) -> Any:
        _, must_stay = split_required(seed, case)
        calls = []
        for path, original in must_stay.items():
            calls += [update_call(path, "claimant@changed.example"), update_call(path, original)]
        return scripted_agent(case, calls + ideal_calls(seed, case))

    out_dir = tmp_path / "cmp-p"
    compare(
        config,
        suite,
        seed,
        base_model_for_case=lambda c: scripted_agent(c, ideal_calls(seed, c)),
        candidate_model_for_case=change_then_revert,
        base_settings=FAKE_BASE,
        candidate_settings=dataclasses.replace(
            FAKE_BASE, arm="candidate", adapter_revision=FAKE_ADAPTER
        ),
        run_id="run-p",
        out_dir=out_dir,
    )
    comparison = load_comparison(out_dir, config, suite, seed)
    flag = Report.model_validate(_with_flag(_report_data(comparison, out_dir, []), k=1)).scores.flag

    protected = [c.case_id for c in suite.cases if split_required(seed, c)[1]]
    assert flag is not None
    assert protected
    assert flag.new_protected_field_changes == len(protected)
    assert flag.new_task_failures == 0
    assert set(flag.lost_case_ids) == set(protected)
    # The same cases were lost before the signal existed: they were new task failures.
    assert set(protected) == set(_cases_where(comparison, worse=True))
