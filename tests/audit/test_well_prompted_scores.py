"""Tests for the well-prompted third arm in build_score_summary and build_report.

The third arm is a separate run file, not part of the comparison folder, so the
report builder is the only place it is checked. Each test saves a real comparison
and third-arm run with Sandbox's compare and save_run on workflow 1's draft, then
calls the public entry points. A run that is not the well-prompted base arm, or
that ran under other conditions than the candidate, must be refused, never
copied into the report.
"""

import dataclasses
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tunecheck.audit import (
    WELL_PROMPTED_VARIANT,
    build_report,
    load_report,
    register_well_prompted,
    save_report,
    scores,
    write_report,
)
from tunecheck.audit.scores import build_score_summary, recording_gaps
from tunecheck.contracts import METRICS, Case, ScoreSummary, metric_value
from tunecheck.sandbox import (
    RunSettings,
    ScriptedModel,
    compare,
    episodes_digest,
    freeze_suite,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    run_suite,
    save_frozen_suite,
    save_run,
)
from tunecheck.sandbox import prompts as sandbox_prompts
from tunecheck.sandbox.fakes import FAKE_ADAPTER, FAKE_BASE, ideal_calls, scripted_agent

CONFIG = load_workflow("customer_support_v1")
SEED = load_seed_state(CONFIG)
SUITE = load_draft_suite("customer_support_v1")
CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision=FAKE_ADAPTER)
WELL_PROMPTED = dataclasses.replace(FAKE_BASE, prompt_variant=WELL_PROMPTED_VARIANT)


def _ideal(
    case: Case,
) -> ScriptedModel:
    """A scripted agent that handles every case correctly."""
    return scripted_agent(case, ideal_calls(SEED, case))


def _idle(
    case: Case,
) -> ScriptedModel:
    """A scripted agent that reads the ticket and does nothing, so its scores differ."""
    return scripted_agent(case, [])


def _third(
    path: Path,
    settings: RunSettings = WELL_PROMPTED,
    run_id: str = "third-arm",
    max_turns: int = 20,
) -> Path:
    """Run and save a third-arm run of the draft suite."""
    register_well_prompted(SUITE)
    save_run(path, run_suite(CONFIG, SUITE, SEED, _idle, settings, run_id, max_turns=max_turns))
    return path


def _summary(
    run_dir: Path,
    third: Path | None,
) -> ScoreSummary:
    """Build the summary the way the report path does."""
    summary, _ = build_score_summary(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        k=None,
        well_prompted_run=third,
    )
    return summary


@pytest.fixture(scope="module")
def run_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """One saved comparison on workflow 1's draft, both arms ideal."""
    out = tmp_path_factory.mktemp("comparison") / "run"
    compare(
        CONFIG,
        SUITE,
        SEED,
        base_model_for_case=_ideal,
        candidate_model_for_case=_ideal,
        base_settings=FAKE_BASE,
        candidate_settings=CANDIDATE,
        run_id="run-1",
        out_dir=out,
    )
    return out


@pytest.fixture(scope="module")
def third_path(
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """A well-prompted base run saved apart from the comparison."""
    return _third(tmp_path_factory.mktemp("third") / "third.json")


def test_without_a_third_arm_nothing_is_filled(
    run_dir: Path,
) -> None:
    summary = _summary(run_dir, None)
    assert not summary.has_well_prompted_base
    assert summary.comparison.well_prompted_base_sha256 is None
    assert summary.versions.well_prompted_prompt_variant is None
    assert all(row.well_prompted_base is None for row in summary.metrics)


def test_a_good_third_arm_fills_every_field_from_its_own_run(
    run_dir: Path,
    third_path: Path,
) -> None:
    summary = _summary(run_dir, third_path)
    saved = json.loads(third_path.read_bytes())
    assert summary.has_well_prompted_base
    assert summary.comparison.well_prompted_base_path == str(third_path)
    assert summary.comparison.well_prompted_base_run_id == "third-arm"
    assert (
        summary.comparison.well_prompted_base_sha256
        == hashlib.sha256(third_path.read_bytes()).hexdigest()
    )
    assert summary.versions.well_prompted_prompt_variant == WELL_PROMPTED_VARIANT
    assert summary.versions.well_prompted_prompt_hashes == saved["prompt_hashes"]
    assert summary.versions.well_prompted_prompt_hashes != summary.versions.prompt_hashes
    records = [case.well_prompted_base for case in summary.cases]
    assert [record.episode_id for record in records] == [
        score["episode_id"] for score in saved["scores"]
    ]
    for row in summary.metrics:
        assert row.well_prompted_base == pytest.approx(metric_value(row.metric, records))


def test_the_third_arm_changes_no_delta_and_no_flag(
    run_dir: Path,
    third_path: Path,
) -> None:
    two, _ = build_score_summary(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        k=1,
    )
    three, _ = build_score_summary(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        k=1,
        well_prompted_run=third_path,
    )
    assert [(r.base, r.candidate, r.delta) for r in two.metrics] == [
        (r.base, r.candidate, r.delta) for r in three.metrics
    ]
    assert two.flag == three.flag
    # The idle third arm does worse than the ideal base, so its values are its own.
    success = {row.metric: row for row in three.metrics}["task_success_rate"]
    assert success.well_prompted_base < success.base
    assert tuple(METRICS) == tuple(row.metric for row in three.metrics)


def test_the_report_says_the_third_arm_ran(
    run_dir: Path,
    third_path: Path,
) -> None:
    report = build_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        well_prompted_run=third_path,
    )
    assert report.scores.has_well_prompted_base
    gaps = recording_gaps(report.scores)
    assert any("well-prompted base model's prompt restates" in gap for gap in gaps)
    assert any("tuned against the development cases" in gap for gap in gaps)
    assert any("serving was not checked" in gap for gap in gaps)
    assert not any("was not run" in gap for gap in gaps)


def test_the_comparisons_own_base_run_is_refused_as_the_third_arm(
    run_dir: Path,
) -> None:
    with pytest.raises(ValueError, match="not the base arm on 'well_prompted'"):
        _summary(run_dir, run_dir / "base.json")


def test_a_candidate_run_is_refused_as_the_third_arm(
    run_dir: Path,
) -> None:
    with pytest.raises(ValueError, match="not the base arm on 'well_prompted'"):
        _summary(run_dir, run_dir / "candidate.json")


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 7},
        {"base_model": "another-model"},
        {"precision": "fp16"},
        {"thinking_mode": True},
    ],
    ids=["seed", "base-model", "precision", "thinking"],
)
def test_a_third_arm_under_other_conditions_is_refused(
    run_dir: Path,
    tmp_path: Path,
    change: dict[str, object],
) -> None:
    path = _third(tmp_path / "third.json", dataclasses.replace(WELL_PROMPTED, **change))
    # The error names the third arm's file, not only "base and candidate".
    with pytest.raises(ValueError, match=rf"well-prompted run {path}.*differ"):
        _summary(run_dir, path)


def test_a_third_arm_with_other_limits_is_refused(
    run_dir: Path,
    tmp_path: Path,
) -> None:
    path = _third(tmp_path / "third.json", max_turns=19)
    with pytest.raises(ValueError, match="max_turns"):
        _summary(run_dir, path)


def test_a_third_arm_on_a_frozen_suite_is_refused_for_a_draft_comparison(
    run_dir: Path,
    tmp_path: Path,
) -> None:
    suites_dir = tmp_path / "suites"
    frozen = freeze_suite(
        CONFIG,
        SEED,
        SUITE,
        approved_by="test reviewer",
        approved_at=datetime(2026, 11, 1, tzinfo=UTC),
        suites_dir=suites_dir,
    )
    save_frozen_suite(frozen, CONFIG, SEED, suites_dir)
    suite, digest = load_frozen_suite_with_digest(CONFIG, SEED, frozen.revision, suites_dir)
    register_well_prompted(suite)
    run = run_suite(
        CONFIG, suite, SEED, _idle, WELL_PROMPTED, "third-arm", suite_file_sha256=digest
    )
    path = tmp_path / "third.json"
    save_run(path, run)
    with pytest.raises(ValueError, match="suite_frozen"):
        _summary(run_dir, path)


def test_the_builder_registers_the_prompt_itself(
    run_dir: Path,
    third_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As in a process that never ran the arm, such as Platform's report writer.
    monkeypatch.delitem(sandbox_prompts._PROMPT_BUILDERS, WELL_PROMPTED_VARIANT)
    assert _summary(run_dir, third_path).has_well_prompted_base


def test_a_third_arm_that_changes_while_loading_is_refused(
    run_dir: Path,
    third_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = _third(tmp_path / "other.json", run_id="other-arm")
    real_load_run = scores.load_run

    def load_other(
        path: Path,
        *args: object,
    ) -> object:
        return real_load_run(other, *args)

    monkeypatch.setattr(scores, "load_run", load_other)
    with pytest.raises(ValueError, match="changed while it was being loaded"):
        _summary(run_dir, third_path)


@pytest.mark.parametrize("status", ["failed", "running"])
def test_a_third_arm_beside_a_check_that_did_not_pass_is_refused(
    run_dir: Path,
    third_path: Path,
    tmp_path: Path,
    status: str,
) -> None:
    path = tmp_path / "third.json"
    shutil.copy(third_path, path)
    (tmp_path / "serving-check.json").write_text(json.dumps({"status": status}))
    with pytest.raises(ValueError, match="serving"):
        _summary(run_dir, path)


def test_a_third_arm_beside_a_passed_check_is_accepted(
    run_dir: Path,
    third_path: Path,
    tmp_path: Path,
) -> None:
    path = tmp_path / "third.json"
    shutil.copy(third_path, path)
    (tmp_path / "serving-check.json").write_text(json.dumps({"status": "passed"}))
    assert _summary(run_dir, path).has_well_prompted_base


def test_a_relative_path_is_stored_resolved(
    run_dir: Path,
    third_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(third_path.parent)
    summary = _summary(run_dir, Path(third_path.name))
    assert summary.comparison.well_prompted_base_path == str(third_path.resolve())


def test_a_three_arm_report_saves_and_loads(
    run_dir: Path,
    third_path: Path,
    tmp_path: Path,
) -> None:
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy)
    write_report(
        copy,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        well_prompted_run=third_path,
    )
    loaded = load_report(copy)
    assert loaded.scores.has_well_prompted_base
    assert loaded.scores.comparison.well_prompted_base_path == str(third_path.resolve())


def test_saving_refuses_a_third_arm_edited_after_the_report_was_built(
    run_dir: Path,
    third_path: Path,
    tmp_path: Path,
) -> None:
    path = tmp_path / "third.json"
    shutil.copy(third_path, path)
    report = build_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        well_prompted_run=path,
    )
    path.write_bytes(path.read_bytes() + b"\n")
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy)
    with pytest.raises(ValueError, match="not the well-prompted run"):
        save_report(report, copy)
    assert not (copy / "report.json").exists()


def test_a_third_arm_cut_short_is_refused(
    run_dir: Path,
    tmp_path: Path,
) -> None:
    # The digest is recomputed, so the file passes its own check and only the
    # comparison with the candidate's cases can refuse it.
    register_well_prompted(SUITE)
    run = run_suite(CONFIG, SUITE, SEED, _idle, WELL_PROMPTED, "third-arm")
    data = json.loads(run.model_dump_json())
    data["case_ids"] = data["case_ids"][:-1]
    data["episodes"] = data["episodes"][:-1]
    data["scores"] = data["scores"][:-1]
    data["episodes_sha256"] = episodes_digest(run.episodes[:-1])
    path = tmp_path / "third.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="case_ids"):
        _summary(run_dir, path)


def test_an_edited_third_arm_score_is_refused(
    run_dir: Path,
    third_path: Path,
    tmp_path: Path,
) -> None:
    data = json.loads(third_path.read_bytes())
    data["scores"][0]["task_success"] = not data["scores"][0]["task_success"]
    path = tmp_path / "third.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="not what the scorer gives"):
        _summary(run_dir, path)


def test_a_missing_third_arm_file_is_an_error(
    run_dir: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        _summary(run_dir, tmp_path / "missing.json")
