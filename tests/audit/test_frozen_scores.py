"""Tests for loading a comparison run on a frozen suite (PR #123's _load_checked).

A run on a frozen suite records suite_file_sha256, the digest of the frozen file
it read. Audit must load it against that exact file, not today's draft, and
refuse it when the file or either arm's record disagrees. Each test runs the
public entry points (build_score_summary, build_report) on a comparison saved
by Sandbox's compare, with workflow 1's draft suite frozen into a temporary
suites folder, so no test depends on a suite in the repo being frozen.
"""

import dataclasses
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from tunecheck.audit import build_report
from tunecheck.audit.scores import build_score_summary
from tunecheck.contracts import Case
from tunecheck.sandbox import (
    ScriptedModel,
    compare,
    freeze_suite,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    save_frozen_suite,
)
from tunecheck.sandbox.fakes import FAKE_ADAPTER, FAKE_BASE, ideal_calls, scripted_agent

CONFIG = load_workflow("customer_support_v1")
SEED = load_seed_state(CONFIG)


def _ideal(
    case: Case,
) -> ScriptedModel:
    """A scripted agent that handles every case correctly."""
    return scripted_agent(case, ideal_calls(SEED, case))


def _summary(
    run_dir: Path,
    suites_dir: Path,
    k: int | None = 3,
) -> object:
    """Build the score summary the way the report path does."""
    summary, _ = build_score_summary(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        k=k,
        suites_dir=suites_dir,
    )
    return summary


def _set_field(
    run_dir: Path,
    arms: tuple[str, ...],
    field: str,
    value: object,
) -> None:
    """Overwrite one top-level field of the named arms' saved runs."""
    for arm in arms:
        path = run_dir / f"{arm}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data[field] = value
        path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture(scope="module")
def frozen_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, str]:
    """Freeze workflow 1's draft into a temporary suites folder and save one comparison on it.

    Returns:
        The suites folder, the comparison folder, and the frozen file's digest.
    """
    root = tmp_path_factory.mktemp("frozen")
    suites_dir = root / "suites"
    frozen = freeze_suite(
        CONFIG,
        SEED,
        load_draft_suite("customer_support_v1"),
        approved_by="test reviewer",
        approved_at=datetime(2026, 11, 1, tzinfo=UTC),
        suites_dir=suites_dir,
    )
    save_frozen_suite(frozen, CONFIG, SEED, suites_dir)
    suite, digest = load_frozen_suite_with_digest(CONFIG, SEED, frozen.revision, suites_dir)
    run_dir = root / "run"
    compare(
        CONFIG,
        suite,
        SEED,
        base_model_for_case=_ideal,
        candidate_model_for_case=_ideal,
        base_settings=FAKE_BASE,
        candidate_settings=dataclasses.replace(
            FAKE_BASE, arm="candidate", adapter_revision=FAKE_ADAPTER
        ),
        run_id="run-1",
        out_dir=run_dir,
        suite_file_sha256=digest,
    )
    return suites_dir, run_dir, digest


@pytest.fixture
def run_copy(
    frozen_run: tuple[Path, Path, str],
    tmp_path: Path,
) -> Path:
    """A copy of the saved comparison that a test may edit."""
    _, run_dir, _ = frozen_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy)
    return copy


def test_a_frozen_run_loads_against_its_frozen_file(
    frozen_run: tuple[Path, Path, str],
) -> None:
    suites_dir, run_dir, _ = frozen_run
    summary = _summary(run_dir, suites_dir)
    assert summary.versions.suite_frozen is True
    assert summary.versions.suite_ref.startswith("customer_support_v1@")
    assert summary.flag is not None


def test_a_frozen_run_builds_a_report_only_with_k(
    frozen_run: tuple[Path, Path, str],
) -> None:
    suites_dir, run_dir, _ = frozen_run
    common = {
        "candidate_source": "imported",
        "dataset_revision": None,
        "sealed_mapping_sha256": None,
        "suites_dir": suites_dir,
    }
    assert build_report(run_dir, k=3, **common).scores.versions.suite_frozen is True
    with pytest.raises(ValidationError, match="needs the flag rule's result"):
        build_report(run_dir, **common)


def test_a_candidate_that_recorded_another_file_is_refused(
    frozen_run: tuple[Path, Path, str],
    run_copy: Path,
) -> None:
    suites_dir, _, _ = frozen_run
    _set_field(run_copy, ("candidate",), "suite_file_sha256", "0" * 64)
    with pytest.raises(ValidationError, match="differ in \\['suite_file_sha256'\\]"):
        _summary(run_copy, suites_dir)


@pytest.mark.parametrize("arms", [("base",), ("base", "candidate")])
def test_a_run_whose_recorded_digest_is_not_the_file_is_refused(
    frozen_run: tuple[Path, Path, str],
    run_copy: Path,
    arms: tuple[str, ...],
) -> None:
    suites_dir, _, _ = frozen_run
    _set_field(run_copy, arms, "suite_file_sha256", "0" * 64)
    with pytest.raises(ValueError, match="not the one the run read"):
        _summary(run_copy, suites_dir)


def test_a_frozen_run_with_no_recorded_digest_is_refused(
    frozen_run: tuple[Path, Path, str],
    run_copy: Path,
) -> None:
    suites_dir, _, _ = frozen_run
    _set_field(run_copy, ("base", "candidate"), "suite_file_sha256", None)
    with pytest.raises(ValidationError, match="records the SHA-256 of the frozen suite file"):
        _summary(run_copy, suites_dir)


def test_an_arm_that_claims_a_draft_suite_is_refused(
    frozen_run: tuple[Path, Path, str],
    run_copy: Path,
) -> None:
    suites_dir, _, _ = frozen_run
    _set_field(run_copy, ("candidate",), "suite_frozen", False)
    with pytest.raises(ValidationError, match="a run on a draft suite has no frozen suite file"):
        _summary(run_copy, suites_dir)


def test_a_frozen_file_rewritten_with_the_same_cases_is_refused(
    frozen_run: tuple[Path, Path, str],
    tmp_path: Path,
) -> None:
    suites_dir, run_dir, _ = frozen_run
    edited = tmp_path / "suites"
    shutil.copytree(suites_dir, edited)
    (frozen_file,) = (edited / "frozen").glob("*.json")
    data = json.loads(frozen_file.read_text(encoding="utf-8"))
    frozen_file.write_text(json.dumps(data, indent=1), encoding="utf-8")
    with pytest.raises(ValueError, match="not the one the run read"):
        _summary(run_dir, edited)


def test_a_suites_folder_without_the_frozen_file_is_refused(
    frozen_run: tuple[Path, Path, str],
    tmp_path: Path,
) -> None:
    _, run_dir, _ = frozen_run
    with pytest.raises(FileNotFoundError, match="no frozen suite at"):
        _summary(run_dir, tmp_path / "empty")
