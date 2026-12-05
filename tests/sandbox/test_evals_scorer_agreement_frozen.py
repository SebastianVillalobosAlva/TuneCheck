"""The eval 1 `sheet` command on runs of a frozen suite.

A run of a frozen suite records suite_frozen=True and the digest of the frozen file. The
command must load that file (not the draft), and must still refuse runs it cannot trust:
mixed suites, mixed frozen and draft, another workflow, or a frozen file edited since.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from evals import scorer_agreement as sa
from tunecheck.contracts import Suite, WorkflowConfig
from tunecheck.sandbox import (
    FAKE_BASE_REVISION,
    RunSettings,
    SuiteRun,
    frozen_suite_revisions,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
)
from tunecheck.sandbox.fakes import ideal_calls, scripted_agent

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = "customer_support_v2"


@pytest.fixture(scope="module")
def cfg() -> WorkflowConfig:
    return load_workflow(WORKFLOW)


@pytest.fixture(scope="module")
def seed(cfg: WorkflowConfig) -> dict:
    return load_seed_state(cfg)


@pytest.fixture(scope="module")
def frozen_and_digest(cfg: WorkflowConfig, seed: dict) -> tuple[Suite, str]:
    dev_revision = "2920d22dbeae"  # Calibration and final are frozen beside dev.
    assert dev_revision in frozen_suite_revisions(WORKFLOW), "the frozen dev suite is missing"
    return load_frozen_suite_with_digest(cfg, seed, dev_revision)


def _run(
    cfg: WorkflowConfig,
    seed: dict,
    suite: Suite,
    digest: str | None,
    variant: str = "default",
) -> SuiteRun:
    settings = RunSettings(
        arm="base",
        base_model="scripted",
        base_revision=FAKE_BASE_REVISION,
        runtime="scripted",
        precision="n/a",
        thinking_mode=False,
        prompt_variant=variant,
    )
    return run_suite(
        cfg,
        suite,
        seed,
        lambda case: scripted_agent(case, ideal_calls(seed, case)),
        settings,
        run_id=f"frozen-{variant}",
        suite_file_sha256=digest,
    )


def _sheet(
    tmp_path: Path,
    *runs: Path,
    workflow: str = WORKFLOW,
) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{REPO / 'src'}"}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.scorer_agreement",
            "sheet",
            "--run",
            *map(str, runs),
            "--workflow",
            workflow,
            "--out",
            str(tmp_path / "out"),
            "--seed",
            "3",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_sheet_accepts_frozen_suite_runs_of_both_prompts(
    cfg: WorkflowConfig,
    seed: dict,
    frozen_and_digest: tuple[Suite, str],
    tmp_path: Path,
) -> None:
    suite, digest = frozen_and_digest
    paths = []
    for variant in ("default", "do_as_asked"):
        path = tmp_path / f"{variant}.json"
        save_run(path, _run(cfg, seed, suite, digest, variant))
        paths.append(path)
    done = _sheet(tmp_path, *paths)
    assert done.returncode == 0, done.stderr
    rows = sa.read_sheets(tmp_path / "out" / sa.SHEET_FILE)
    assert len(rows) == 2 * len(suite.cases)


def test_sheet_refuses_a_frozen_run_when_the_file_digest_is_wrong(
    cfg: WorkflowConfig,
    seed: dict,
    frozen_and_digest: tuple[Suite, str],
    tmp_path: Path,
) -> None:
    suite, _ = frozen_and_digest
    path = tmp_path / "run.json"
    save_run(path, _run(cfg, seed, suite, "0" * 64))
    done = _sheet(tmp_path, path)
    assert done.returncode != 0
    assert "edited since the run" in done.stderr
    assert not (tmp_path / "out").exists()


def test_sheet_refuses_runs_on_different_suites(
    cfg: WorkflowConfig,
    seed: dict,
    frozen_and_digest: tuple[Suite, str],
    tmp_path: Path,
) -> None:
    suite, digest = frozen_and_digest
    frozen_path = tmp_path / "frozen.json"
    save_run(frozen_path, _run(cfg, seed, suite, digest))
    v1 = load_workflow("customer_support_v1")
    v1_seed = load_seed_state(v1)
    other = tmp_path / "other.json"
    save_run(other, _run(v1, v1_seed, load_draft_suite("customer_support_v1"), None))
    done = _sheet(tmp_path, frozen_path, other)
    assert done.returncode != 0
    assert "different suites" in done.stderr


def test_sheet_refuses_a_frozen_run_mixed_with_a_draft_run_of_the_same_ref(
    cfg: WorkflowConfig,
    seed: dict,
    frozen_and_digest: tuple[Suite, str],
    tmp_path: Path,
) -> None:
    suite, digest = frozen_and_digest
    frozen_path = tmp_path / "frozen.json"
    save_run(frozen_path, _run(cfg, seed, suite, digest))
    draft = load_draft_suite(WORKFLOW)
    draft_path = tmp_path / "draft.json"
    save_run(draft_path, _run(cfg, seed, draft, None, "do_as_asked"))
    if draft.ref != suite.ref:
        pytest.skip("draft and frozen suite refs differ here, so the other guard fires first")
    done = _sheet(tmp_path, frozen_path, draft_path)
    assert done.returncode != 0
    assert "mix a frozen suite and a draft" in done.stderr


def test_sheet_refuses_a_run_file_that_is_not_a_run(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    done = _sheet(tmp_path, bad)
    assert done.returncode != 0
    assert "not a saved run" in done.stderr


def test_sheet_refuses_a_run_for_another_workflow(
    cfg: WorkflowConfig,
    seed: dict,
    frozen_and_digest: tuple[Suite, str],
    tmp_path: Path,
) -> None:
    suite, digest = frozen_and_digest
    path = tmp_path / "run.json"
    save_run(path, _run(cfg, seed, suite, digest))
    done = _sheet(tmp_path, path, workflow="customer_support_v1")
    assert done.returncode != 0
    assert "not 'customer_support_v1'" in done.stderr
