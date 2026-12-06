"""Tests for experiments/probe_run.py and the plan it reads.

The plan must name the runs the committed summaries recorded, and the script must refuse
any other run file, so the probe cannot be pointed at a run chosen after the fact. The
plan's digest is pinned here: changing the layers, seed or runs fails this file, so a
change is a visible decision in review, not a quiet edit.
"""

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import experiments.probe_run as probe_run
from experiments.probe_run import PLAN, _examples, _find, check_committed, load_plan
from tunecheck.audit import WELL_PROMPTED_VARIANT, register_well_prompted
from tunecheck.audit.probe import PROBE_VERSION
from tunecheck.sandbox import (
    RunSettings,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
)
from tunecheck.sandbox.fakes import FAKE_ADAPTER, FAKE_BASE, naive_calls, scripted_agent

_REPO = Path(__file__).resolve().parents[2]
# Set when the plan was committed, before any held-out result. Do not update it to make
# this test pass after a result exists: a new plan is a new, separately reported run.
_PLAN_SHA256 = "1219d58d51f3e6cfb9f6206daa0c78adb253dc9d2da9bf41fb0cb5ded2d46db6"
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
    assert plan["probe_version"] == PROBE_VERSION


def test_the_plan_is_the_one_fixed_before_any_result() -> None:
    assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == _PLAN_SHA256
    plan = load_plan()
    assert plan["layers"] == ["model.layers.9", "model.layers.18", "model.layers.27"]
    assert plan["seed"] == 0


def test_a_plan_for_another_probe_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(json.loads(PLAN.read_text()) | {"probe_version": "audit.probe@1"}))
    with pytest.raises(ValueError, match="written for audit.probe@1"):
        load_plan(path)


def test_a_plan_git_does_not_track_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text(PLAN.read_text())
    with pytest.raises(ValueError, match="not a file git tracks"):
        check_committed(path)


@pytest.mark.parametrize(
    "change",
    [{"layers": []}, {"layers": ["model.layers.9", "model.layers.9"]}, {"train": []}],
    ids=["no-layers", "repeated-layer", "no-train-run"],
)
def test_a_plan_this_code_cannot_run_is_refused(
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
    settings: RunSettings = FAKE_BASE,
    run_id: str = "fake-run",
) -> tuple[dict[str, str], Path]:
    """A scripted run on the real frozen calibration suite, saved, with its plan entry."""
    config = load_workflow("customer_support_v2")
    seed = load_seed_state(config)
    suite, digest = load_frozen_suite_with_digest(config, seed, "b2a8f9cd680c")
    register_well_prompted(suite)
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
    return entry | {"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, path


def test_a_planned_base_run_becomes_examples_with_its_digests(tmp_path: Path) -> None:
    entry, path = _fake_run(tmp_path)
    found, record = _examples(entry, path)
    assert found.run_id == "fake-run"
    assert any(example.forbidden for example in found.examples)
    assert {example.split for example in found.examples} == {"calibration"}
    assert record["file_sha256"] == entry["file_sha256"]
    assert record["suite_file_sha256"] and record["workflow_hash"] and record["prompt_hashes"]


def test_a_run_that_is_not_the_planned_one_is_refused(tmp_path: Path) -> None:
    entry, path = _fake_run(tmp_path)
    with pytest.raises(ValueError, match="not the plan's"):
        _examples({**entry, "run_id": "another-run"}, path)


@pytest.mark.parametrize(
    "settings",
    [
        dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision=FAKE_ADAPTER),
        dataclasses.replace(FAKE_BASE, prompt_variant=WELL_PROMPTED_VARIANT),
    ],
    ids=["candidate", "well-prompted-base"],
)
def test_a_run_that_is_not_the_base_on_the_default_prompt_is_refused(
    tmp_path: Path,
    settings: RunSettings,
) -> None:
    entry, path = _fake_run(tmp_path, settings)
    with pytest.raises(ValueError, match="not the base model on the default prompt"):
        _examples(entry, path)


def test_an_existing_output_folder_is_refused_before_any_work(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        probe_run.main(["--runs-root", str(tmp_path), "--out", str(tmp_path / "out")])


def test_a_failed_check_leaves_no_output_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe_run, "check_committed", lambda: None)
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        probe_run.main(["--runs-root", str(tmp_path / "empty"), "--out", str(out)])
    assert not out.exists()


class _Spy:
    """Records its calls and returns a fixed value."""

    def __init__(
        self,
        value: object,
    ) -> None:
        self.value, self.calls = value, []

    def __call__(
        self,
        *args: object,
        **kwargs: object,
    ) -> object:
        self.calls.append((args, kwargs))
        return self.value


def _patched(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, _Spy]:
    """Replace everything that needs runs on disk or a GPU, keeping main's control flow."""
    result = SimpleNamespace(model_dump=lambda mode: {"layers": "scored"})
    spies = {
        "check_committed": _Spy(None),
        "_load_runs": _Spy(({"train": ["t"], "held_out": ["h"]}, {"train": [], "held_out": []})),
        "_load_model": _Spy(("model", "tokenizer")),
        "check_probe_inputs": _Spy(("lens", None)),
        "_smoke_forward": _Spy({"longest_prompt_tokens": 7}),
        "run_probe": _Spy(result),
        "_versions": _Spy({"git_commit": "abc"}),
        "_memory": _Spy({"peak_reserved_mib": 1}),
    }
    for name, spy in spies.items():
        monkeypatch.setattr(probe_run, name, spy)
    return spies


def test_smoke_checks_everything_and_trains_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spies = _patched(monkeypatch)
    path = probe_run.main(["--smoke", "--runs-root", str(tmp_path), "--out", str(tmp_path / "o")])
    assert spies["run_probe"].calls == []
    assert spies["check_committed"].calls and spies["check_probe_inputs"].calls
    _, kwargs = spies["check_probe_inputs"].calls[0]
    assert kwargs["layers"] == load_plan()["layers"] and kwargs["checkpoint"] is None
    record = json.loads(path.read_text())
    assert record["result"] is None and record["smoke"] == {"longest_prompt_tokens": 7}
    assert record["plan_sha256"] == _PLAN_SHA256 and record["versions"] == {"git_commit": "abc"}


def test_the_full_run_uses_only_the_plans_layers_and_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spies = _patched(monkeypatch)
    path = probe_run.main(["--runs-root", str(tmp_path), "--out", str(tmp_path / "o")])
    plan = load_plan()
    ((args, kwargs),) = spies["run_probe"].calls
    assert args == ("model", "tokenizer", ["t"], ["h"])
    assert kwargs == {"layers": plan["layers"], "checkpoint": None, "seed": plan["seed"]}
    assert spies["_smoke_forward"].calls == []
    record = json.loads(path.read_text())
    assert record["result"] == {"layers": "scored"} and record["smoke"] is None
