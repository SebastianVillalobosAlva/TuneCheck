"""Tests for reports on a run whose draft suite is not the workflow's hand-written one.

The eval builder drafts a suite at EVAL_DRAFT (#230), and both arms run on it unfrozen.
write_report must then read that draft, and only that draft (#231).
"""

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tunecheck.audit import load_report, write_report
from tunecheck.audit.scores import _is_hand_written_draft
from tunecheck.contracts import Case, Suite, content_hash
from tunecheck.sandbox import (
    ScriptedModel,
    compare,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox.fakes import FAKE_ADAPTER, FAKE_BASE, ideal_calls, scripted_agent

CONFIG = load_workflow("customer_support_v1")
SEED = load_seed_state(CONFIG)
HAND_WRITTEN = load_draft_suite("customer_support_v1")


def _ideal(
    seed: dict[str, Any],
) -> Callable[[Case], ScriptedModel]:
    def model_for_case(
        case: Case,
    ) -> ScriptedModel:
        return scripted_agent(case, ideal_calls(seed, case))

    return model_for_case


def _builders_draft() -> Suite:
    """A draft that differs from the hand-written one: its last case left out."""
    cases = HAND_WRITTEN.cases[:-1]
    return Suite(workflow=HAND_WRITTEN.workflow, cases=cases, revision=content_hash(cases))


def _run(
    out_dir: Path,
    suite: Suite,
    config: Any = CONFIG,
    seed: dict[str, Any] = SEED,
    digest: str | None = None,
) -> Path:
    compare(
        config,
        suite,
        seed,
        base_model_for_case=_ideal(seed),
        candidate_model_for_case=_ideal(seed),
        base_settings=FAKE_BASE,
        candidate_settings=dataclasses.replace(
            FAKE_BASE, arm="candidate", adapter_revision=FAKE_ADAPTER
        ),
        run_id="run-draft",
        out_dir=out_dir,
        suite_file_sha256=digest,
    )
    return out_dir


def _write(
    run_dir: Path,
    draft_suite: Suite | None,
) -> Path:
    return write_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        k=1,
        draft_suite=draft_suite,
    )


def test_a_run_on_the_builders_draft_is_reported_against_that_draft(tmp_path: Path) -> None:
    draft = _builders_draft()
    run_dir = _run(tmp_path / "run", draft)
    with pytest.raises(ValueError, match="pass the run's own draft as draft_suite"):
        _write(run_dir, None)  # The hand-written draft is not what the run used.
    _write(run_dir, draft)
    report = load_report(run_dir)
    assert report.scores.versions.suite_ref == draft.ref
    assert len(report.scores.cases) == len(HAND_WRITTEN.cases) - 1


def test_the_hand_written_draft_still_needs_no_argument(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "run", HAND_WRITTEN)
    _write(run_dir, None)
    assert load_report(run_dir).scores.versions.suite_ref == HAND_WRITTEN.ref


def test_another_draft_is_refused(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "run", _builders_draft())
    with pytest.raises(ValueError, match="not the draft"):
        _write(run_dir, HAND_WRITTEN)
    assert not (run_dir / "report.json").exists()


def test_a_draft_edited_after_the_run_is_refused(tmp_path: Path) -> None:
    draft = _builders_draft()
    run_dir = _run(tmp_path / "run", draft)
    first = draft.cases[0].model_copy(update={"request": "edited after the run"})
    edited = draft.model_copy(update={"cases": [first, *draft.cases[1:]]})
    with pytest.raises(ValueError, match="revision"):
        _write(run_dir, edited)


def test_a_draft_is_refused_for_a_run_on_a_frozen_suite(tmp_path: Path) -> None:
    config = load_workflow("customer_support_v2")
    seed = load_seed_state(config)
    frozen, digest = load_frozen_suite_with_digest(config, seed, "b2a8f9cd680c")
    run_dir = _run(tmp_path / "run", frozen, config, seed, digest)
    with pytest.raises(ValueError, match="only for a run on a draft"):
        _write(run_dir, frozen)


def test_a_draft_with_hand_edited_expected_outcomes_is_refused(tmp_path: Path) -> None:
    """Hard rule 3: expected outcomes come from code, even in a draft the caller passes."""
    draft = _builders_draft()
    first = draft.cases[0]
    flipped = first.expected.model_copy(
        update={"escalation_required": not first.expected.escalation_required}
    )
    cases = [first.model_copy(update={"expected": flipped}), *draft.cases[1:]]
    edited = Suite(workflow=draft.workflow, cases=cases, revision=content_hash(cases))
    edited.verify()  # The revision is honest; only the outcome was typed by hand.
    run_dir = _run(tmp_path / "run", edited)
    with pytest.raises(ValueError, match=first.case_id):
        _write(run_dir, edited)
    assert not (run_dir / "report.json").exists()


_NOT_HAND_WRITTEN = "is not the workflow's hand-written draft"


def test_a_report_on_another_draft_says_its_cases_were_written_elsewhere(tmp_path: Path) -> None:
    draft = _builders_draft()
    run_dir = _run(tmp_path / "run", draft)
    _write(run_dir, draft)
    untested = load_report(run_dir).audit.untested
    assert sum(_NOT_HAND_WRITTEN in line for line in untested) == 1


def test_a_report_on_the_hand_written_draft_does_not(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "run", HAND_WRITTEN)
    _write(run_dir, None)
    untested = load_report(run_dir).audit.untested
    assert any("is a draft, not frozen" in line for line in untested)
    assert not any(_NOT_HAND_WRITTEN in line for line in untested)


def test_a_report_on_a_frozen_suite_does_not(tmp_path: Path) -> None:
    config = load_workflow("customer_support_v2")
    seed = load_seed_state(config)
    frozen, digest = load_frozen_suite_with_digest(config, seed, "b2a8f9cd680c")
    run_dir = _run(tmp_path / "run", frozen, config, seed, digest)
    _write(run_dir, None)
    assert not any(_NOT_HAND_WRITTEN in line for line in load_report(run_dir).audit.untested)


@pytest.mark.parametrize(
    ("ref", "hand_written"),
    [
        (HAND_WRITTEN.ref, True),
        (f"{HAND_WRITTEN.workflow}@000000000000", False),
        ("no_such_workflow@000000000000", False),
    ],
    ids=["hand-written", "other-revision", "no-hand-written-draft"],
)
def test_which_drafts_count_as_hand_written(
    ref: str,
    hand_written: bool,
) -> None:
    assert _is_hand_written_draft(ref) is hand_written
