"""Saved runs carry two digests (decision record 0007, pull request B).

episodes_sha256 pins the episodes in a saved run. suite_file_sha256 pins the frozen
suite file a run loaded. Each rule is tested on both sides: the untouched file loads
and the edited one is refused. Everything goes through the public functions.
"""

import dataclasses
import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, Suite, WorkflowConfig
from tunecheck.sandbox import (
    SCORER_VERSION,
    ChatModel,
    check_frozen_suite_file,
    compare,
    compare_with_saved_base,
    episodes_digest,
    freeze_suite,
    frozen_suite_path,
    load_comparison,
    load_draft_suite,
    load_frozen_suite,
    load_frozen_suite_with_digest,
    load_run,
    read_comparison_unchecked,
    rescore_comparison,
    rescore_run,
    run_suite,
    save_frozen_suite,
    save_run,
)
from tunecheck.sandbox.fakes import FAKE_BASE, fake_comparison, ideal_calls, scripted_agent

CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="adapter-1")
WHEN = datetime(2026, 11, 16, 12, 0, tzinfo=UTC)


@pytest.fixture
def suite() -> Suite:
    return load_draft_suite("customer_support_v1")


def _ideal(seed: dict[str, Any]) -> Callable[[Case], ChatModel]:
    return lambda case: scripted_agent(case, ideal_calls(seed, case))


def _saved(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    path: Path,
) -> Path:
    save_run(path, run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r"))
    return path


def _edit(
    path: Path,
    change: Callable[[dict[str, Any]], None],
) -> None:
    """Rewrite a saved file after change, without touching its digest."""
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _slower(run: dict[str, Any]) -> None:
    """One byte of one episode: a timing no score reads, so only the digest can catch it."""
    run["episodes"][0]["elapsed_s"] += 1.0


@pytest.fixture
def frozen_dir(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> Path:
    """A suites folder holding the frozen suite."""
    folder = tmp_path / "suites"
    save_frozen_suite(
        freeze_suite(config, seed, suite, approved_by="Sam", approved_at=WHEN, suites_dir=folder),
        config,
        seed,
        folder,
    )
    return folder


# --- episodes_sha256 ----------------------------------------------------------------


def test_the_digest_is_the_documented_form_and_save_run_writes_it(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    run = run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r")
    form = json.dumps(
        [e.model_dump(mode="json") for e in run.episodes],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    assert run.episodes_sha256 == hashlib.sha256(form.encode("utf-8")).hexdigest()
    assert run.episodes_sha256 == episodes_digest(run.episodes)
    save_run(tmp_path / "run.json", run)
    saved = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert saved["episodes_sha256"] == run.episodes_sha256 and saved["schema_version"] == 3


def test_the_digest_ignores_how_the_file_was_written_but_not_the_episodes(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    path = _saved(config, suite, seed, tmp_path / "run.json")
    run = load_run(path, config, suite, seed)
    # Another indent and key order: the same run, the same digest.
    reordered = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(reversed(reordered.items())), indent=4), encoding="utf-8")
    assert load_run(path, config, suite, seed).episodes_sha256 == run.episodes_sha256
    assert episodes_digest(run.episodes[::-1]) != run.episodes_sha256  # Order matters.


def test_an_unchanged_run_loads_and_one_edited_episode_is_refused(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    path = _saved(config, suite, seed, tmp_path / "run.json")
    load_run(path, config, suite, seed)  # Untouched, it loads.
    _edit(path, _slower)
    with pytest.raises(ValueError, match="episodes_sha256"):
        load_run(path, config, suite, seed)


def test_load_comparison_and_the_unchecked_read_refuse_an_edited_episode(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    out = tmp_path / "c"
    fake_comparison("regressed", run_id="r", out_dir=out)
    load_comparison(out, config, suite, seed)
    _edit(out / "candidate.json", _slower)
    with pytest.raises(ValueError, match="episodes_sha256"):
        load_comparison(out, config, suite, seed)
    with pytest.raises(ValueError, match="episodes_sha256"):
        read_comparison_unchecked(out)


def test_a_run_saved_under_the_old_schema_is_refused_with_a_pointer(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    path = _saved(config, suite, seed, tmp_path / "run.json")

    def as_version_2(run: dict[str, Any]) -> None:
        run["schema_version"] = 2
        del run["episodes_sha256"], run["suite_file_sha256"]

    _edit(path, as_version_2)
    with pytest.raises(ValueError, match=r"schema_version 2.*reads 3.*read_comparison_unchecked"):
        load_run(path, config, suite, seed)
    with pytest.raises(ValueError, match="schema_version 2"):
        rescore_run(path, config, suite, seed)


def test_a_rescore_keeps_the_digest_and_refuses_an_edited_episode(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    fake_comparison("regressed", run_id="r", out_dir=old)
    before = {
        a: json.loads((old / f"{a}.json").read_text())["episodes_sha256"]
        for a in ("base", "candidate")
    }

    def older_scorer(run: dict[str, Any]) -> None:
        run["scorer_version"] = "3"
        for score in run["scores"]:
            score["scorer_version"] = "3"

    for arm in ("base", "candidate"):
        _edit(old / f"{arm}.json", older_scorer)
    comparison, _ = rescore_comparison(old, new, config, suite, seed)
    assert comparison.base.scorer_version == SCORER_VERSION
    for arm in ("base", "candidate"):
        saved = json.loads((new / f"{arm}.json").read_text())
        assert saved["episodes_sha256"] == before[arm]
    load_comparison(new, config, suite, seed)

    # After a real scorer bump the old check cannot tell an edit from a scoring change.
    _edit(old / "candidate.json", _slower)
    with pytest.raises(ValueError, match="episodes_sha256"):
        rescore_run(old / "candidate.json", config, suite, seed)
    with pytest.raises(ValueError, match="episodes_sha256"):
        rescore_comparison(old, tmp_path / "again", config, suite, seed)
    assert not (tmp_path / "again").exists()


# --- pairing.json --------------------------------------------------------------------


def _paired(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> Path:
    base_path = _saved(config, suite, seed, tmp_path / "base.json")
    compare_with_saved_base(
        config,
        suite,
        seed,
        base_path=base_path,
        candidate_model_for_case=_ideal(seed),
        candidate_settings=CANDIDATE,
        run_id="cand",
        out_dir=tmp_path / "c",
    )
    return tmp_path / "c"


def test_pairing_records_the_base_episodes_digest_and_a_different_one_is_refused(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    out = _paired(config, suite, seed, tmp_path)
    pairing = json.loads((out / "pairing.json").read_text())
    base = load_run(out / "base.json", config, suite, seed)
    assert pairing["base_episodes_sha256"] == base.episodes_sha256
    assert pairing["base_sha256"] == hashlib.sha256((out / "base.json").read_bytes()).hexdigest()
    assert load_comparison(out, config, suite, seed).reuses_saved_base is True

    _edit(out / "pairing.json", lambda p: p.update(base_episodes_sha256="0" * 64))
    with pytest.raises(ValueError, match="base_episodes_sha256"):
        load_comparison(out, config, suite, seed)
    with pytest.raises(ValueError, match="base_episodes_sha256"):
        read_comparison_unchecked(out)


# --- suite_file_sha256 ---------------------------------------------------------------


def test_loading_a_frozen_suite_gives_the_digest_of_the_file_read(
    config: WorkflowConfig, seed: dict[str, Any], suite: Suite, frozen_dir: Path
) -> None:
    loaded, digest = load_frozen_suite_with_digest(config, seed, suite.revision, frozen_dir)
    path = frozen_suite_path(config.workflow, suite.revision, frozen_dir)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert loaded == load_frozen_suite(config, seed, suite.revision, frozen_dir)


def test_a_run_on_a_frozen_suite_records_the_file_digest_and_the_check_passes(
    config: WorkflowConfig, seed: dict[str, Any], suite: Suite, frozen_dir: Path, tmp_path: Path
) -> None:
    frozen, digest = load_frozen_suite_with_digest(config, seed, suite.revision, frozen_dir)
    run = run_suite(config, frozen, seed, _ideal(seed), FAKE_BASE, "r", suite_file_sha256=digest)
    assert run.suite_frozen and run.suite_file_sha256 == digest
    check_frozen_suite_file(run, frozen_dir)

    save_run(tmp_path / "run.json", run)
    loaded = load_run(tmp_path / "run.json", config, frozen, seed)
    assert loaded.suite_file_sha256 == digest
    check_frozen_suite_file(loaded, frozen_dir)

    # The digest is a condition, so a candidate on the same file pairs and one on another does not.
    comparison = compare(
        config,
        frozen,
        seed,
        base_model_for_case=_ideal(seed),
        candidate_model_for_case=_ideal(seed),
        base_settings=FAKE_BASE,
        candidate_settings=CANDIDATE,
        run_id="c",
        out_dir=tmp_path / "cmp",
        suite_file_sha256=digest,
    )
    assert comparison.candidate.suite_file_sha256 == digest
    assert load_comparison(tmp_path / "cmp", config, frozen, seed).base.suite_file_sha256 == digest


def test_editing_the_approver_in_the_frozen_file_fails_the_check(
    config: WorkflowConfig, seed: dict[str, Any], suite: Suite, frozen_dir: Path
) -> None:
    frozen, digest = load_frozen_suite_with_digest(config, seed, suite.revision, frozen_dir)
    run = run_suite(config, frozen, seed, _ideal(seed), FAKE_BASE, "r", suite_file_sha256=digest)
    path = frozen_suite_path(config.workflow, suite.revision, frozen_dir)
    _edit(path, lambda data: data["suite"].update(approved_by="Someone Else"))

    # The suite still loads, since its revision covers only the cases: that is the gap.
    assert load_frozen_suite(config, seed, suite.revision, frozen_dir).approved_by == "Someone Else"
    with pytest.raises(ValueError, match="not the frozen suite file"):
        check_frozen_suite_file(run, frozen_dir)
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        check_frozen_suite_file(run, frozen_dir)


def test_a_frozen_suite_run_must_carry_the_digest_and_a_draft_run_records_none(
    config: WorkflowConfig, seed: dict[str, Any], suite: Suite, frozen_dir: Path
) -> None:
    frozen, digest = load_frozen_suite_with_digest(config, seed, suite.revision, frozen_dir)
    with pytest.raises(ValueError, match="load_frozen_suite_with_digest"):
        run_suite(config, frozen, seed, _ideal(seed), FAKE_BASE, "r")
    with pytest.raises(ValueError, match="draft suite"):
        run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r", suite_file_sha256=digest)

    draft_run = run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r")
    assert draft_run.suite_frozen is False and draft_run.suite_file_sha256 is None
    check_frozen_suite_file(draft_run, frozen_dir)  # Nothing to check.


def test_a_saved_base_passes_its_frozen_file_digest_to_the_candidate(
    config: WorkflowConfig, seed: dict[str, Any], suite: Suite, frozen_dir: Path, tmp_path: Path
) -> None:
    frozen, digest = load_frozen_suite_with_digest(config, seed, suite.revision, frozen_dir)
    base = run_suite(config, frozen, seed, _ideal(seed), FAKE_BASE, "b", suite_file_sha256=digest)
    save_run(tmp_path / "base.json", base)
    comparison = compare_with_saved_base(
        config,
        frozen,
        seed,
        base_path=tmp_path / "base.json",
        candidate_model_for_case=_ideal(seed),
        candidate_settings=CANDIDATE,
        run_id="cand",
        out_dir=tmp_path / "c",
    )
    assert comparison.candidate.suite_file_sha256 == digest
    assert load_comparison(tmp_path / "c", config, frozen, seed).reuses_saved_base
