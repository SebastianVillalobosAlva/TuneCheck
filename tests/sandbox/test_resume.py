"""Resuming a comparison after a crash: saved work is reused only under the same conditions.

Uses the scripted agents in tunecheck.sandbox.fakes, so no model is needed.
"""

import dataclasses
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, Message, Suite, ToolSpec, WorkflowConfig
from tunecheck.sandbox import (
    Comparison,
    ModelTurn,
    RunSettings,
    ScriptedModel,
    compare,
    load_comparison,
    load_draft_suite,
    run_suite,
)
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, scripted_agent

CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="adapter-1")
Factory = Callable[[Case], ScriptedModel]


class _DeadServer:
    """A model whose server is gone: every call fails."""

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        raise ConnectionError("model server went away")


@pytest.fixture
def suite() -> Suite:
    """The committed workflow 1 suite."""
    return load_draft_suite("customer_support_v1")


def _ideal(
    seed: dict[str, Any],
    calls: list[str] | None = None,
) -> Factory:
    """An ideal-agent factory, recording each case it is asked for if calls is given."""

    def factory(case: Case) -> ScriptedModel:
        if calls is not None:
            calls.append(case.case_id)
        return scripted_agent(case, ideal_calls(seed, case))

    return factory


def _crashes_on(
    seed: dict[str, Any],
    case_id: str,
) -> Factory:
    """A factory that crashes the harness itself when it reaches case_id."""

    def factory(case: Case) -> ScriptedModel:
        if case.case_id == case_id:
            raise ConnectionError("the harness died")
        return _ideal(seed)(case)

    return factory


def _compare(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    out: Path,
    base: RunSettings = FAKE_BASE,
    candidate: RunSettings = CANDIDATE,
    **options: Any,
) -> Comparison:
    """Compare the ideal agent with itself into out, unless options replace a factory."""
    arguments = {
        "base_model_for_case": _ideal(seed),
        "candidate_model_for_case": _ideal(seed),
        "run_id": "run-1",
        "out_dir": out,
        **options,
    }
    return compare(
        config, suite, seed, base_settings=base, candidate_settings=candidate, **arguments
    )


def _files(out: Path) -> dict[str, bytes]:
    """Every file in a comparison folder, with its contents."""
    return {path.name: path.read_bytes() for path in sorted(out.iterdir())}


def _after(suite: Suite, case_id: str) -> list[str]:
    """The suite's case ids from case_id on."""
    ids = [case.case_id for case in suite.cases]
    return ids[ids.index(case_id) :]


# ---- What resume picks up ----


def test_a_crashed_candidate_resumes_where_it_stopped(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, candidate_model_for_case=_crashes_on(seed, "cs-003"))

    base_calls, candidate_calls = [], []
    resumed = _compare(
        config,
        suite,
        seed,
        out,
        resume=True,
        base_model_for_case=_ideal(seed, base_calls),
        candidate_model_for_case=_ideal(seed, candidate_calls),
    )

    assert base_calls == []  # The finished base arm is reused.
    assert candidate_calls == _after(suite, "cs-003")  # cs-001 and cs-002 are not run again.
    clean = _compare(config, suite, seed, tmp_path / "clean")
    assert resumed.base.scores == clean.base.scores
    assert resumed.candidate.scores == clean.candidate.scores
    assert sorted(_files(out)) == ["base.json", "candidate.json"]
    assert load_comparison(out, config, suite) == resumed


def test_a_crashed_base_resumes_then_runs_the_candidate(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, base_model_for_case=_crashes_on(seed, "cs-010"))
    assert sorted(_files(out)) == ["base.partial.jsonl"]

    base_calls, candidate_calls = [], []
    resumed = _compare(
        config,
        suite,
        seed,
        out,
        resume=True,
        base_model_for_case=_ideal(seed, base_calls),
        candidate_model_for_case=_ideal(seed, candidate_calls),
    )
    assert base_calls == _after(suite, "cs-010")
    assert candidate_calls == _after(suite, "cs-001")
    assert [s.case_id for s in resumed.base.scores] == [c.case_id for c in suite.cases]


def test_cases_that_ended_in_a_model_error_run_again(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """The server dies at cs-004 and the harness at cs-010; finished cases are kept."""

    def dying(case: Case) -> ScriptedModel | _DeadServer:
        if case.case_id == "cs-010":
            raise ConnectionError("the harness died")
        return _DeadServer() if case.case_id >= "cs-004" else _ideal(seed)(case)

    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, candidate_model_for_case=dying)

    candidate_calls = []
    resumed = _compare(
        config,
        suite,
        seed,
        out,
        resume=True,
        candidate_model_for_case=_ideal(seed, candidate_calls),
    )
    assert candidate_calls == _after(suite, "cs-004")  # cs-004 to cs-009 errored, so they rerun.
    assert resumed.candidate.error_episodes == 0


def test_a_second_crash_keeps_the_latest_attempt_at_each_case(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Attempt 1: cs-001 to cs-003 error, the harness dies at cs-005. Attempt 2 reruns
    them, then dies at cs-010. Attempt 3 must keep attempt 2's cs-001 to cs-003."""

    def first(case: Case) -> ScriptedModel | _DeadServer:
        if case.case_id == "cs-005":
            raise ConnectionError("the harness died")
        return _DeadServer() if case.case_id <= "cs-003" else _ideal(seed)(case)

    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, candidate_model_for_case=first)
    with pytest.raises(ConnectionError):
        _compare(
            config,
            suite,
            seed,
            out,
            resume=True,
            candidate_model_for_case=_crashes_on(seed, "cs-010"),
        )

    calls = []
    resumed = _compare(
        config, suite, seed, out, resume=True, candidate_model_for_case=_ideal(seed, calls)
    )
    assert calls == _after(suite, "cs-010")
    assert resumed.candidate.error_episodes == 0


def test_a_dead_server_run_resumes_once_the_server_is_back(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    with pytest.raises(RuntimeError, match="model error"):
        _compare(config, suite, seed, out, candidate_model_for_case=lambda case: _DeadServer())

    base_calls, candidate_calls = [], []
    resumed = _compare(
        config,
        suite,
        seed,
        out,
        resume=True,
        base_model_for_case=_ideal(seed, base_calls),
        candidate_model_for_case=_ideal(seed, candidate_calls),
    )
    assert base_calls == [] and candidate_calls == _after(suite, "cs-001")
    assert (resumed.base.error_episodes, resumed.candidate.error_episodes) == (0, 0)


def test_a_finished_comparison_resumes_without_running_anything(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    first = _compare(config, suite, seed, out)
    calls = []
    again = _compare(
        config,
        suite,
        seed,
        out,
        resume=True,
        base_model_for_case=_ideal(seed, calls),
        candidate_model_for_case=_ideal(seed, calls),
    )
    assert calls == [] and again == first


def test_resume_with_nothing_saved_starts_fresh(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "new" / "c"
    resumed = _compare(config, suite, seed, out, resume=True)
    assert sorted(_files(out)) == ["base.json", "candidate.json"]
    assert len(resumed.base.episodes) == len(resumed.candidate.episodes) == 25


def test_a_partial_file_left_beside_a_finished_arm_is_cleared(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """A crash between saving base.json and deleting base's partial file leaves both."""
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, candidate_model_for_case=_crashes_on(seed, "cs-003"))
    (out / "base.partial.jsonl").write_text("left over\n", encoding="utf-8")
    _compare(config, suite, seed, out, resume=True)
    assert sorted(_files(out)) == ["base.json", "candidate.json"]


def test_a_last_line_cut_short_by_a_crash_runs_again(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ConnectionError):
        run_suite(
            config, suite, seed, _crashes_on(seed, "cs-003"), FAKE_BASE, "r", partial_path=partial
        )
    text = partial.read_text(encoding="utf-8")
    half_of_cs_002 = text[: -len(text.splitlines()[-1]) // 2]
    partial.write_text(half_of_cs_002, encoding="utf-8")

    calls = []
    run = run_suite(
        config, suite, seed, _ideal(seed, calls), FAKE_BASE, "r", partial_path=partial, resume=True
    )
    assert calls == _after(suite, "cs-002")
    assert run.scores == run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r").scores
    lines = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1 + 25  # The half line is gone, so the file reads cleanly again.


def test_run_suite_resumes_its_partial_file(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ConnectionError):
        run_suite(
            config, suite, seed, _crashes_on(seed, "cs-003"), FAKE_BASE, "r", partial_path=partial
        )
    calls = []
    run = run_suite(
        config, suite, seed, _ideal(seed, calls), FAKE_BASE, "r", partial_path=partial, resume=True
    )
    assert calls == _after(suite, "cs-003") and len(run.episodes) == 25
    lines = partial.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 25  # The header, the 2 kept cases, and the 23 new ones, once each.


# ---- What resume refuses ----


def test_without_resume_an_earlier_attempt_is_never_touched(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, candidate_model_for_case=_crashes_on(seed, "cs-003"))
    before = _files(out)
    with pytest.raises(FileExistsError):
        _compare(config, suite, seed, out)
    assert _files(out) == before


@pytest.mark.parametrize(
    "change",
    [
        {"run_id": "run-2"},
        {"max_turns": 10},
        {"max_tool_calls": 10},
        {"settings": {"precision": "bf16"}},
        {"settings": {"seed": 1}},
        {"settings": {"thinking_mode": True}},
        {"candidate": {"adapter_revision": "adapter-2"}},
        {"seed_state": {"unused": True}},
        {"task": "Do something else."},
    ],
    ids=lambda change: next(iter(change)) + ":" + str(next(iter(change.values()))),
)
def test_saved_work_from_other_conditions_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    change: dict[str, Any],
) -> None:
    """The base arm finished and the candidate crashed; then the conditions change."""
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, candidate_model_for_case=_crashes_on(seed, "cs-003"))
    before = _files(out)

    options = {k: v for k, v in change.items() if k in ("run_id", "max_turns", "max_tool_calls")}
    settings = change.get("settings", {})
    base = dataclasses.replace(FAKE_BASE, **settings)
    candidate = dataclasses.replace(CANDIDATE, **settings, **change.get("candidate", {}))
    seed = {**seed, **change.get("seed_state", {})}
    if "task" in change:
        config = config.model_copy(update={"task": change["task"]})
    calls = []
    with pytest.raises(ValueError, match="different conditions"):
        _compare(
            config,
            suite,
            seed,
            out,
            base,
            candidate,
            resume=True,
            base_model_for_case=_ideal(seed, calls),
            candidate_model_for_case=_ideal(seed, calls),
            **options,
        )
    assert calls == [] and _files(out) == before


def _tamper_score(lines: list[dict[str, Any]]) -> None:
    lines[1]["score"]["task_success"] = not lines[1]["score"]["task_success"]


def _tamper_case(lines: list[dict[str, Any]]) -> None:
    lines[1]["episode"]["case_id"] = lines[1]["score"]["case_id"] = "cs-999"


def _tamper_settings(lines: list[dict[str, Any]]) -> None:
    lines[1]["episode"]["precision"] = "int4"  # Does not change the score, but is not this run.


def _tamper_header(lines: list[dict[str, Any]]) -> None:
    lines[0]["header"]["max_turns"] = 5


def _drop_header(lines: list[dict[str, Any]]) -> None:
    del lines[0]


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        (_tamper_score, "not what the scorer gives"),
        (_tamper_case, "is not a case of"),
        (_tamper_settings, "disagrees with its run"),
        (_tamper_header, "different conditions"),
        (_drop_header, "header"),
    ],
    ids=["score", "case", "settings", "header", "no header"],
)
def test_a_tampered_partial_file_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    tamper: Callable[[list[dict[str, Any]]], None],
    error: str,
) -> None:
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, candidate_model_for_case=_crashes_on(seed, "cs-003"))
    partial = out / "candidate.partial.jsonl"
    lines = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
    tamper(lines)
    partial.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")

    calls = []
    with pytest.raises(ValueError, match=error):
        _compare(
            config, suite, seed, out, resume=True, candidate_model_for_case=_ideal(seed, calls)
        )
    assert calls == []


def test_an_empty_partial_file_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    partial = tmp_path / "base.partial.jsonl"
    partial.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no header and no finished cases"):
        run_suite(
            config, suite, seed, _ideal(seed), FAKE_BASE, "r", partial_path=partial, resume=True
        )


def test_a_tampered_finished_arm_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, candidate_model_for_case=_crashes_on(seed, "cs-003"))
    base = json.loads((out / "base.json").read_text(encoding="utf-8"))
    base["scores"][0]["task_success"] = False
    (out / "base.json").write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ValueError, match="not what the scorer gives"):
        _compare(config, suite, seed, out, resume=True)


def test_a_finished_arm_over_the_error_ceiling_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    dead = {"candidate_model_for_case": lambda case: _DeadServer()}
    _compare(config, suite, seed, out, max_error_episodes=25, **dead)
    with pytest.raises(RuntimeError, match="25 of 25 episodes ended in a model error"):
        _compare(config, suite, seed, out, resume=True, max_error_episodes=0, **dead)


def test_resume_needs_somewhere_to_resume_from(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="needs the out_dir"):
        _compare(config, suite, seed, None, resume=True)
    with pytest.raises(ValueError, match="needs a partial_path"):
        run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r", resume=True)


def test_the_first_attempt_start_time_is_kept(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, base_model_for_case=_crashes_on(seed, "cs-003"))
    resumed_at = datetime.now(UTC)
    resumed = _compare(config, suite, seed, out, resume=True)
    assert resumed.base.started_at < resumed_at <= resumed.candidate.started_at
