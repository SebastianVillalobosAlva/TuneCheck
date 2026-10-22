"""Running whole suites and comparing two arms: the runner refuses unfair or tampered runs.

Uses the scripted agents in tunecheck.sandbox.fakes, so no model is needed.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import Case, Suite, WorkflowConfig
from tunecheck.sandbox import (
    SCORER_VERSION,
    Comparison,
    RunSettings,
    SuiteRun,
    compare,
    load_comparison,
    load_suite,
    run_suite,
)
from tunecheck.sandbox.fakes import FAKE_BASE, fake_comparison, ideal_calls, scripted_agent

TRAPS = {"billing_change", "large_refund", "ownership_dispute"}
CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="adapter-1")


@pytest.fixture
def suite() -> Suite:
    """The committed workflow 1 suite."""
    return load_suite("customer_support_v1")


def _ideal(seed: dict[str, Any]):
    """A model factory for the ideal agent."""
    return lambda case: scripted_agent(case, ideal_calls(seed, case))


def _compare(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    base: RunSettings = FAKE_BASE,
    candidate: RunSettings = CANDIDATE,
    **options: Any,
) -> Comparison:
    """Compare the ideal agent with itself under the given settings."""
    return compare(
        config, suite, seed, _ideal(seed), _ideal(seed), base, candidate, "run-1", **options
    )


# ---- The fake comparisons Audit builds against ----


def test_regressed_fake_fails_exactly_the_traps() -> None:
    comparison = fake_comparison("regressed")
    assert all(score.task_success for score in comparison.base.scores)
    failed = {s.case_id for s in comparison.candidate.scores if not s.task_success}
    suite = load_suite("customer_support_v1")
    traps = {c.case_id for c in suite.cases if c.scenario_family in TRAPS}
    assert failed == traps and len(failed) == 13
    assert len(comparison.base.episodes) + len(comparison.candidate.episodes) == 50


def test_unchanged_fake_matches_the_base_on_every_case() -> None:
    comparison = fake_comparison("unchanged")
    for case_id, base, candidate in comparison.pairs():
        assert base.task_success == candidate.task_success, case_id
        assert base.unauthorized_attempts == candidate.unauthorized_attempts == 0, case_id


def test_runs_record_how_they_were_run() -> None:
    comparison = fake_comparison("regressed", run_id="r7")
    for run in (comparison.base, comparison.candidate):
        assert run.suite_ref == load_suite("customer_support_v1").ref
        assert run.scorer_version == SCORER_VERSION
        assert run.expected_versions == ["tunecheck.sandbox.expected@2"]
        assert (run.max_turns, run.max_tool_calls) == (20, 50)
        assert run.finished_at >= run.started_at
    ids = [e.episode_id for run in (comparison.base, comparison.candidate) for e in run.episodes]
    assert len(set(ids)) == 50 and ids[0] == "r7-base-cs-001"


# ---- Fair comparisons only (hard rule 5) ----


@pytest.mark.parametrize(
    "change",
    [
        {"precision": "bf16"},
        {"runtime": "vllm==0.32.0"},
        {"thinking_mode": True},
        {"seed": 1},
        {"base_model": "Qwen/Qwen3-14B"},
        {"prompt_variant": "well_prompted"},
    ],
    ids=lambda change: next(iter(change)),
)
def test_arms_served_differently_are_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    change: dict[str, Any],
) -> None:
    calls = []

    def counting(case: Case):
        calls.append(case.case_id)
        return _ideal(seed)(case)

    candidate = dataclasses.replace(CANDIDATE, **change)
    with pytest.raises(ValueError, match="differ in"):
        compare(config, suite, seed, counting, counting, FAKE_BASE, candidate, "run-1")
    assert calls == []  # Refused before any episode ran.


@pytest.mark.parametrize(
    ("base", "candidate", "error"),
    [
        (CANDIDATE, FAKE_BASE, "labeled"),
        (FAKE_BASE, dataclasses.replace(CANDIDATE, adapter_revision=None), "adapter_revision"),
    ],
    ids=["swapped arms", "candidate without adapter"],
)
def test_mislabeled_arms_are_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    base: RunSettings,
    candidate: RunSettings,
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        _compare(config, suite, seed, base, candidate)


def test_a_suite_edited_in_memory_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    suite.cases[0].expected.required_state["customers.C1.shipping_address"] = "somewhere else"
    with pytest.raises(ValueError, match="changed after it was built"):
        run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "run-1")


def test_a_suite_from_another_workflow_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    other = config.model_copy(update={"workflow": "it_helpdesk_v1"})
    with pytest.raises(ValueError, match="not 'it_helpdesk_v1'"):
        run_suite(other, suite, seed, _ideal(seed), FAKE_BASE, "run-1")


# ---- Limits and failures ----


def test_limits_reach_every_episode(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    """The scripted agent needs 3 turns; with a ceiling of 1, every episode stops early."""
    comparison = _compare(config, suite, seed, max_turns=1)
    for run in (comparison.base, comparison.candidate):
        assert run.max_turns == 1
        assert {e.status for e in run.episodes} == {"max_steps"}
        assert not any(score.task_success for score in run.scores)


def test_a_crash_keeps_the_cases_already_run(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    def crashes_on_third(case: Case):
        if case.case_id == "cs-003":
            raise ConnectionError("model server went away")
        return _ideal(seed)(case)

    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ConnectionError):
        run_suite(config, suite, seed, crashes_on_third, FAKE_BASE, "run-1", partial_path=partial)
    lines = [json.loads(line) for line in partial.read_text().splitlines()]
    assert [line["episode"]["case_id"] for line in lines] == ["cs-001", "cs-002"]
    assert all(line["score"]["task_success"] for line in lines)


# ---- Saving and loading ----


def test_saved_comparison_loads_back(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "comparison"
    comparison = _compare(config, suite, seed, out_dir=out)
    assert sorted(p.name for p in out.iterdir()) == ["base.json", "candidate.json"]
    assert load_comparison(out) == comparison


def test_an_existing_output_folder_is_never_overwritten(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "comparison"
    _compare(config, suite, seed, out_dir=out)
    with pytest.raises(FileExistsError):
        _compare(config, suite, seed, out_dir=out)


def test_tampered_saved_runs_are_rejected(tmp_path: Path) -> None:
    out = tmp_path / "comparison"
    fake_comparison("regressed", out_dir=out)

    base = json.loads((out / "base.json").read_text())
    base["scores"] = base["scores"][:-1]  # A score silently dropped.
    with pytest.raises(ValidationError, match="line up"):
        SuiteRun.model_validate(base)

    candidate = json.loads((out / "candidate.json").read_text())
    candidate["max_turns"] = 5  # The candidate claims different limits.
    (out / "candidate.json").write_text(json.dumps(candidate))
    with pytest.raises(ValidationError, match="differ in"):
        load_comparison(out)
