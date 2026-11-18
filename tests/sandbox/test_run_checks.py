"""Run checks: a comparison folder with a check that did not pass is refused everywhere it is read.

A run check is a "<name>-check.json" file another section writes (Training's
serving-check.json). Sandbox reads only its string "status".
"""

import json
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Suite, WorkflowConfig
from tunecheck.sandbox import (
    Comparison,
    load_comparison,
    load_draft_suite,
    read_comparison_unchecked,
    read_run_checks,
    rescore_comparison,
)
from tunecheck.sandbox.fakes import fake_comparison


@pytest.fixture
def suite() -> Suite:
    return load_draft_suite("customer_support_v1")


def _write(
    folder: Path,
    name: str,
    content: Any,
) -> None:
    text = content if isinstance(content, str) else json.dumps(content)
    (folder / name).write_text(text, encoding="utf-8")


def _folder(
    tmp_path: Path,
    name: str = "run",
) -> Path:
    out_dir = tmp_path / name
    fake_comparison("unchanged", run_id="r", out_dir=out_dir)
    return out_dir


def _load(
    out_dir: Path,
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> Comparison:
    return load_comparison(out_dir, config, suite, seed)


def test_no_check_file_loads(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any]
) -> None:
    out_dir = _folder(tmp_path)
    assert _load(out_dir, config, suite, seed).run_checks == {}
    assert read_run_checks(out_dir) == {}


def test_a_passed_check_loads_and_is_carried(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any]
) -> None:
    out_dir = _folder(tmp_path)
    _write(out_dir, "serving-check.json", {"status": "passed", "evidence": {}, "errors": []})
    assert _load(out_dir, config, suite, seed).run_checks == {"serving": "passed"}


@pytest.mark.parametrize("status", ["failed", "running", "PASSED", "ok", ""])
def test_a_check_that_is_not_exactly_passed_is_refused(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any], status: str
) -> None:
    out_dir = _folder(tmp_path)
    _write(out_dir, "serving-check.json", {"status": status})
    with pytest.raises(ValueError, match=f'serving-check.json says "{status}"'):
        _load(out_dir, config, suite, seed)


def test_a_running_check_says_it_did_not_finish(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any]
) -> None:
    out_dir = _folder(tmp_path)
    _write(out_dir, "serving-check.json", {"status": "running"})
    with pytest.raises(ValueError, match="did not finish"):
        _load(out_dir, config, suite, seed)


@pytest.mark.parametrize(
    "content",
    ["{not json", "[]", '"passed"', {"evidence": {}}, {"status": 1}, {"status": None}],
)
def test_a_malformed_check_is_refused_naming_the_file(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any], content: Any
) -> None:
    out_dir = _folder(tmp_path)
    _write(out_dir, "serving-check.json", content)
    with pytest.raises(ValueError, match=r"serving-check\.json"):
        _load(out_dir, config, suite, seed)
    with pytest.raises(ValueError, match=r"serving-check\.json"):
        read_run_checks(out_dir)


@pytest.mark.parametrize("name", ["notes.json", "serving_check.json", "serving-check.json.bak"])
def test_files_not_named_like_a_check_are_ignored(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any], name: str
) -> None:
    out_dir = _folder(tmp_path)
    _write(out_dir, name, {"status": "failed"})
    assert _load(out_dir, config, suite, seed).run_checks == {}


def test_one_failed_check_among_passed_ones_is_refused_by_name(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any]
) -> None:
    out_dir = _folder(tmp_path)
    _write(out_dir, "serving-check.json", {"status": "passed"})
    _write(out_dir, "data-check.json", {"status": "failed"})
    with pytest.raises(ValueError, match=r"data-check\.json says \"failed\"") as error:
        _load(out_dir, config, suite, seed)
    assert "serving-check.json" not in str(error.value)


def test_checks_are_listed_sorted_by_name(tmp_path: Path) -> None:
    out_dir = _folder(tmp_path)
    _write(out_dir, "serving-check.json", {"status": "passed"})
    _write(out_dir, "data-check.json", {"status": "failed"})
    assert list(read_run_checks(out_dir).items()) == [("data", "failed"), ("serving", "passed")]


def test_the_unchecked_reader_still_reads_a_failed_run(tmp_path: Path) -> None:
    out_dir = _folder(tmp_path)
    _write(out_dir, "serving-check.json", {"status": "failed"})
    assert read_comparison_unchecked(out_dir).base.run_id == "r"


@pytest.mark.parametrize("status", ["failed", "PASSED"])
def test_resume_refuses_a_check_that_failed_or_is_unknown(tmp_path: Path, status: str) -> None:
    out_dir = _folder(tmp_path)
    _write(out_dir, "serving-check.json", {"status": status})
    with pytest.raises(ValueError, match="serving-check.json"):
        fake_comparison("unchanged", run_id="r", out_dir=out_dir, resume=True)


def test_resume_allows_a_running_check_and_finishes(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any]
) -> None:
    out_dir = tmp_path / "half"
    out_dir.mkdir()
    _write(out_dir, "serving-check.json", {"status": "running"})
    resumed = fake_comparison("unchanged", run_id="r", out_dir=out_dir, resume=True)
    assert (out_dir / "candidate.json").exists()
    assert resumed.run_checks == {}
    # The audit would now write "passed"; until then the folder does not load.
    with pytest.raises(ValueError, match="did not finish"):
        _load(out_dir, config, suite, seed)
    _write(out_dir, "serving-check.json", {"status": "passed"})
    assert _load(out_dir, config, suite, seed).run_checks == {"serving": "passed"}


def test_rescore_refuses_a_source_with_a_check_that_did_not_pass(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any]
) -> None:
    out_dir, new_dir = _folder(tmp_path), tmp_path / "new"
    _write(out_dir, "serving-check.json", {"status": "failed"})
    with pytest.raises(ValueError, match=r"serving-check\.json says \"failed\""):
        rescore_comparison(out_dir, new_dir, config, suite, seed)
    assert not new_dir.exists()


def test_rescore_copies_a_passed_check_unchanged(
    tmp_path: Path, config: WorkflowConfig, suite: Suite, seed: dict[str, Any]
) -> None:
    out_dir, new_dir = _folder(tmp_path), tmp_path / "new"
    _write(out_dir, "serving-check.json", {"status": "passed", "evidence": {"pid": 7}})
    rescore_comparison(out_dir, new_dir, config, suite, seed)
    assert (new_dir / "serving-check.json").read_bytes() == (
        out_dir / "serving-check.json"
    ).read_bytes()
    assert _load(new_dir, config, suite, seed).run_checks == {"serving": "passed"}
