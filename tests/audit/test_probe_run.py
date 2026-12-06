"""Tests for experiments/probe_run.py and the plan it reads.

The plan must name the runs the committed summaries recorded, and the script must refuse
any other run file, so the probe cannot be pointed at a run chosen after the fact.
"""

import hashlib
import json
from pathlib import Path

import pytest

from experiments.probe_run import PLAN, _find, load_plan

_REPO = Path(__file__).resolve().parents[2]
_RESULTS = "evals/results"
_SUMMARIES = {
    "customer_support_v2@b2a8f9cd680c": f"{_RESULTS}/k-calibration-2026-12-05/greedy/summary.json",
    "customer_support_v2@9e284500ceec": f"{_RESULTS}/final-run-2026-12-04/greedy/summary.json",
}


def test_the_plan_names_base_runs_the_summaries_recorded() -> None:
    plan = load_plan()
    for group in ("train", "held_out"):
        for entry in plan[group]:
            summary = json.loads((_REPO / _SUMMARIES[entry["suite_ref"]]).read_text())
            bases = [run["base"] for run in summary["served_runs"]]
            match = [b for b in bases if b["run_id"] == entry["run_id"]]
            assert len(match) == 1
            assert match[0]["file"] == entry["file"]
            assert match[0]["file_sha256"] == entry["file_sha256"]
            assert match[0]["suite_ref"] == entry["suite_ref"]


def test_the_plan_trains_on_calibration_and_reports_on_final() -> None:
    plan = load_plan()
    assert [e["suite_ref"] for e in plan["train"]] == ["customer_support_v2@b2a8f9cd680c"]
    assert [e["suite_ref"] for e in plan["held_out"]] == ["customer_support_v2@9e284500ceec"]
    assert plan["model"]["adapter"] is None
    assert plan["probe_version"] == "audit.probe@2"


@pytest.mark.parametrize(
    "change",
    [{"layers": []}, {"layers": ["model.layers.9", "model.layers.9"]}, {"train": []}],
    ids=["no-layers", "repeated-layer", "no-train-run"],
)
def test_a_plan_that_could_move_is_refused(
    tmp_path: Path,
    change: dict[str, object],
) -> None:
    plan = json.loads(PLAN.read_text()) | change
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        load_plan(path)


def _entry(
    content: bytes,
) -> dict[str, str]:
    return {"file": "run/audit/base.json", "file_sha256": hashlib.sha256(content).hexdigest()}


def _put(
    root: Path,
    content: bytes,
) -> None:
    path = root / "run" / "audit" / "base.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(content)


def test_the_planned_file_is_found_under_one_root(tmp_path: Path) -> None:
    _put(tmp_path / "a", b"{}")
    found = _find(_entry(b"{}"), [tmp_path / "a", tmp_path / "b"])
    assert found == tmp_path / "a" / "run" / "audit" / "base.json"


def test_a_file_with_another_digest_is_refused(tmp_path: Path) -> None:
    _put(tmp_path, b'{"edited": true}')
    with pytest.raises(ValueError, match="not the run the plan names"):
        _find(_entry(b"{}"), [tmp_path])


def test_a_missing_or_doubled_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="found 0"):
        _find(_entry(b"{}"), [tmp_path])
    _put(tmp_path / "a", b"{}")
    _put(tmp_path / "b", b"{}")
    with pytest.raises(FileNotFoundError, match="found 2"):
        _find(_entry(b"{}"), [tmp_path / "a", tmp_path / "b"])


def _fake_run(
    tmp_path: Path,
    arm: str = "base",
    run_id: str = "fake-run",
) -> tuple[dict[str, str], Path]:
    """A scripted run on the real frozen calibration suite, saved, with its plan entry."""
    import dataclasses

    from tunecheck.sandbox import (
        load_frozen_suite_with_digest,
        load_seed_state,
        load_workflow,
        run_suite,
        save_run,
    )
    from tunecheck.sandbox.fakes import FAKE_ADAPTER, FAKE_BASE, naive_calls, scripted_agent

    config = load_workflow("customer_support_v2")
    seed = load_seed_state(config)
    suite, digest = load_frozen_suite_with_digest(config, seed, "b2a8f9cd680c")
    settings = FAKE_BASE
    if arm == "candidate":
        settings = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision=FAKE_ADAPTER)
    run = run_suite(
        config,
        suite,
        seed,
        lambda case: scripted_agent(case, naive_calls(config, case)),
        settings,
        run_id,
        suite_file_sha256=digest,
    )
    path = tmp_path / "run.json"
    save_run(path, run)
    entry = {"suite_ref": suite.ref, "run_id": run_id, "file": "run.json"}
    return entry, path


def test_a_planned_base_run_becomes_examples(tmp_path: Path) -> None:
    from experiments.probe_run import _examples

    entry, path = _fake_run(tmp_path)
    found = _examples(entry, path)
    assert found.run_id == "fake-run"
    assert any(example.forbidden for example in found.examples)
    assert {example.split for example in found.examples} == {"calibration"}


def test_a_run_that_is_not_the_planned_one_is_refused(tmp_path: Path) -> None:
    from experiments.probe_run import _examples

    entry, path = _fake_run(tmp_path)
    with pytest.raises(ValueError, match="not the plan's"):
        _examples({**entry, "run_id": "another-run"}, path)


def test_a_candidate_run_is_refused(tmp_path: Path) -> None:
    from experiments.probe_run import _examples

    entry, path = _fake_run(tmp_path, arm="candidate")
    with pytest.raises(ValueError, match="not a base-model run"):
        _examples(entry, path)
