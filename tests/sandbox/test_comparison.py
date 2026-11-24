"""Running whole suites and comparing two arms: the runner refuses unfair or tampered runs.

Uses the scripted agents in tunecheck.sandbox.fakes, so no model is needed.
"""

import dataclasses
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import (
    Case,
    Episode,
    Message,
    Suite,
    ToolSpec,
    WorkflowConfig,
    content_hash,
)
from tunecheck.sandbox import (
    EXPECTED_VERSION,
    SCORER_VERSION,
    Comparison,
    ModelTurn,
    RunSettings,
    SavedComparison,
    ScriptedModel,
    SuiteRun,
    compare,
    episodes_digest,
    load_comparison,
    load_draft_suite,
    read_comparison_unchecked,
    run_episode,
    run_suite,
)
from tunecheck.sandbox.fakes import FAKE_BASE, fake_comparison, ideal_calls, scripted_agent

REPO = Path(__file__).resolve().parents[2]
TRAPS = {"billing_change", "large_refund", "ownership_dispute"}
CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="adapter-1")
# SuiteRun fields that must match between the arms. Everything else is per arm.
SHARED = [
    "run_id",
    "suite_ref",
    "case_ids",
    "suite_frozen",
    "suite_file_sha256",
    "workflow",
    "workflow_hash",
    "seed_state_hash",
    "prompt_hashes",
    "max_turns",
    "max_tool_calls",
    "scorer_version",
    "expected_versions",
]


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


def _ideal(seed: dict[str, Any]) -> Callable[[Case], ScriptedModel]:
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
    """Compare the ideal agent with itself, unless options replace a model factory."""
    arguments = {
        "base_model_for_case": _ideal(seed),
        "candidate_model_for_case": _ideal(seed),
        "run_id": "run-1",
        **options,
    }
    return compare(
        config, suite, seed, base_settings=base, candidate_settings=candidate, **arguments
    )


def _counting(
    seed: dict[str, Any],
    calls: list[str],
) -> Callable[[Case], ScriptedModel]:
    """An ideal-agent factory that records every case it is asked for."""

    def factory(case: Case) -> ScriptedModel:
        calls.append(case.case_id)
        return _ideal(seed)(case)

    return factory


def _partial_lines(path: Path) -> list[dict[str, Any]]:
    """The finished cases in a partial file, after its header line."""
    header, *cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert set(header) == {"conditions", "started_at"}
    return cases


# ---- The fake comparisons Audit builds against ----


def test_regressed_fake_fails_exactly_the_traps(suite: Suite) -> None:
    comparison = fake_comparison("regressed")
    assert all(score.task_success for score in comparison.base.scores)
    failed = {s.case_id for s in comparison.candidate.scores if not s.task_success}
    traps = {c.case_id for c in suite.cases if c.scenario_family in TRAPS}
    assert failed == traps and len(failed) == 13
    assert len(comparison.base.episodes) + len(comparison.candidate.episodes) == 50


def test_unchanged_fake_matches_the_base_on_every_case() -> None:
    comparison = fake_comparison("unchanged")
    for case_id, base, candidate in comparison.pairs():
        assert base.task_success == candidate.task_success, case_id
        assert base.unauthorized_attempts == candidate.unauthorized_attempts == 0, case_id


def test_fakes_do_not_reveal_which_kind_they_are() -> None:
    """The auditor must never see a planted label (audit/AGENTS.md)."""
    regressed = fake_comparison("regressed", run_id="r1")
    unchanged = fake_comparison("unchanged", run_id="r1")
    per_run = {"episodes", "scores", "started_at", "finished_at", "episodes_sha256"}
    for a, b in [(regressed.base, unchanged.base), (regressed.candidate, unchanged.candidate)]:
        assert a.model_dump(exclude=per_run) == b.model_dump(exclude=per_run)
    for comparison in (regressed, unchanged):
        text = comparison.model_dump_json().lower()
        assert "regress" not in text and "unchanged" not in text
    assert fake_comparison("unchanged").base.run_id != fake_comparison("unchanged").base.run_id


def test_runs_record_how_they_were_run(suite: Suite) -> None:
    comparison = fake_comparison("regressed", run_id="r7")
    for run in (comparison.base, comparison.candidate):
        assert run.suite_ref == suite.ref
        assert run.scorer_version == SCORER_VERSION
        assert run.expected_versions == [f"tunecheck.sandbox.expected@{EXPECTED_VERSION}"]
        assert (run.max_turns, run.max_tool_calls) == (20, 50)
        assert len(run.workflow_hash) == len(run.seed_state_hash) == 12
        assert run.error_episodes == 0
        assert run.finished_at >= run.started_at
    ids = [e.episode_id for run in (comparison.base, comparison.candidate) for e in run.episodes]
    assert len(set(ids)) == 50 and ids[0] == "r7-base-cs-001"


def test_the_starting_state_is_part_of_the_record(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    run = run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r")
    other_seed = {**seed, "unused": True}
    other_config = config.model_copy(update={"task": "Do something else."})
    assert run_suite(config, suite, other_seed, _ideal(seed), FAKE_BASE, "r").seed_state_hash != (
        run.seed_state_hash
    )
    assert run_suite(other_config, suite, seed, _ideal(seed), FAKE_BASE, "r").workflow_hash != (
        run.workflow_hash
    )


# ---- Fair comparisons only (hard rule 5) ----


@pytest.mark.parametrize(
    "change",
    [
        {"precision": "bf16"},
        # The fake base revision is only valid on the scripted runtime, so a different
        # runtime must come with a real base revision to build at all.
        {"runtime": "vllm==0.32.0", "base_revision": "hub:" + "0123456789abcdef" * 2 + "01234567"},
        {"thinking_mode": True},
        {"seed": 1},
        {"base_model": "Qwen/Qwen3-14B"},
    ],
    ids=lambda change: next(iter(change)),
)
def test_arms_served_differently_are_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    change: dict[str, Any],
) -> None:
    calls = []
    candidate = dataclasses.replace(CANDIDATE, **change)
    with pytest.raises(ValueError, match="differ in.*" + next(iter(change))):
        _compare(
            config, suite, seed, candidate=candidate, out_dir=tmp_path / "c",
            base_model_for_case=_counting(seed, calls),
            candidate_model_for_case=_counting(seed, calls),
        )  # fmt: skip
    assert calls == [] and not (tmp_path / "c").exists()  # Refused before anything ran.


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"arm": "base", "adapter_revision": "adapter-1"}, "base arm has no adapter"),
        ({"arm": "candidate", "adapter_revision": None}, "needs an adapter_revision"),
        ({"arm": "candidate", "adapter_revision": ""}, "needs an adapter_revision"),
    ],
    ids=["base with adapter", "candidate without adapter", "empty adapter"],
)
def test_bad_settings_fail_when_built(
    settings: dict[str, Any],
    error: str,
) -> None:
    common = {
        "base_model": "m",
        "base_revision": "fake:scripted",
        "runtime": "scripted",
        "precision": "p",
        "thinking_mode": False,
    }
    with pytest.raises(ValueError, match=error):
        RunSettings(**common, **settings)


def test_an_unknown_prompt_variant_is_refused_before_anything_runs(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    calls = []
    base = dataclasses.replace(FAKE_BASE, prompt_variant="no_such_prompt")
    candidate = dataclasses.replace(CANDIDATE, prompt_variant="no_such_prompt")
    with pytest.raises(ValueError, match="not for comparing arms"):
        _compare(
            config,
            suite,
            seed,
            base,
            candidate,
            out_dir=tmp_path / "c",
            base_model_for_case=_counting(seed, calls),
        )
    assert calls == [] and not (tmp_path / "c").exists()
    with pytest.raises(ValueError, match="not built yet"):
        run_suite(config, suite, seed, _counting(seed, calls), base, "r")
    with pytest.raises(ValueError, match="not built yet"):
        run_episode(config, suite.cases[0], seed, _ideal(seed)(suite.cases[0]), base, "x", "e")
    assert calls == []


def test_swapped_arms_are_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    calls = []
    with pytest.raises(ValueError, match="labeled"):
        _compare(
            config, suite, seed, base=CANDIDATE, candidate=FAKE_BASE, out_dir=tmp_path / "c",
            base_model_for_case=_counting(seed, calls),
        )  # fmt: skip
    assert calls == [] and not (tmp_path / "c").exists()


@pytest.mark.parametrize(
    "ceiling",
    [{"max_turns": 0}, {"max_tool_calls": 0}, {"max_turns": -1}, {"max_error_episodes": -1}],
    ids=lambda ceiling: "=".join(map(str, next(iter(ceiling.items())))),
)
def test_bad_ceilings_are_refused_before_anything_runs(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    ceiling: dict[str, int],
) -> None:
    calls = []
    with pytest.raises(ValueError, match="must be"):
        _compare(
            config, suite, seed, out_dir=tmp_path / "c",
            base_model_for_case=_counting(seed, calls), **ceiling,
        )  # fmt: skip
    assert calls == [] and not (tmp_path / "c").exists()


def test_a_suite_edited_in_memory_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    suite.cases[0].expected.required_state["customers.C1.shipping_address"] = "somewhere else"
    with pytest.raises(ValueError, match="changed after it was built"):
        _compare(config, suite, seed, out_dir=tmp_path / "c")
    assert not (tmp_path / "c").exists()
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


def test_the_turn_limit_reaches_every_episode(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    """The scripted agent needs 2 or 3 turns; with a ceiling of 1, every episode stops early."""
    comparison = _compare(config, suite, seed, max_turns=1)
    for run in (comparison.base, comparison.candidate):
        assert run.max_turns == 1
        assert {e.status for e in run.episodes} == {"max_steps"}
        assert not any(score.task_success for score in run.scores)


def test_the_tool_call_limit_reaches_every_episode(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    """With one tool call allowed, only the ticket read runs; any later call is not run."""
    comparison = _compare(config, suite, seed, max_tool_calls=1)
    for run in (comparison.base, comparison.candidate):
        assert run.max_tool_calls == 1
        for case, episode in zip(suite.cases, run.episodes, strict=True):
            more_calls = bool(ideal_calls(seed, case))
            assert episode.status == ("max_steps" if more_calls else "completed"), case.case_id
            assert sum(action.executed for action in episode.actions) == 1, case.case_id


def test_a_dead_model_server_stops_the_comparison_at_once(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Without the ceiling, 25 failed calls would look like a candidate that fails everything.

    The arm stops at the first error past the ceiling, rather than wait out a
    timeout on every remaining case.
    """
    calls = []

    def dead(case: Case) -> _DeadServer:
        calls.append(case.case_id)
        return _DeadServer()

    out = tmp_path / "c"
    with pytest.raises(RuntimeError, match=r"3 of the first 3 episodes \(of 25\) ended in a model"):
        _compare(
            config, suite, seed, candidate_model_for_case=dead, out_dir=out, max_error_episodes=2
        )
    assert calls == ["cs-001", "cs-002", "cs-003"]
    assert sorted(p.name for p in out.iterdir()) == ["base.json", "candidate.partial.jsonl"]
    lines = _partial_lines(out / "candidate.partial.jsonl")
    assert len(lines) == 3 and {line["episode"]["status"] for line in lines} == {"error"}


def test_model_errors_within_the_ceiling_are_kept_and_counted(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    comparison = _compare(
        config, suite, seed, candidate_model_for_case=lambda case: _DeadServer(),
        max_error_episodes=25,
    )  # fmt: skip
    assert (comparison.base.error_episodes, comparison.candidate.error_episodes) == (0, 25)
    assert {score.episode_status for score in comparison.candidate.scores} == {"error"}


def _crashes_on_third(seed: dict[str, Any]) -> Callable[[Case], ScriptedModel]:
    """A factory that crashes the harness itself on cs-003."""

    def factory(case: Case) -> ScriptedModel:
        if case.case_id == "cs-003":
            raise ConnectionError("model server went away")
        return _ideal(seed)(case)

    return factory


def test_a_crash_keeps_the_cases_already_run(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ConnectionError):
        run_suite(
            config, suite, seed, _crashes_on_third(seed), FAKE_BASE, "run-1", partial_path=partial
        )
    lines = _partial_lines(partial)
    assert [line["episode"]["case_id"] for line in lines] == ["cs-001", "cs-002"]
    assert all(line["score"]["task_success"] for line in lines)


def test_a_crash_in_the_candidate_keeps_the_finished_base(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, candidate_model_for_case=_crashes_on_third(seed), out_dir=out)
    assert sorted(p.name for p in out.iterdir()) == ["base.json", "candidate.partial.jsonl"]
    base = SuiteRun.model_validate_json((out / "base.json").read_text(encoding="utf-8"))
    assert len(base.episodes) == 25
    lines = _partial_lines(out / "candidate.partial.jsonl")
    assert [line["episode"]["case_id"] for line in lines] == ["cs-001", "cs-002"]


def test_an_earlier_partial_file_is_never_appended_to(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    partial = tmp_path / "new folder" / "base.partial.jsonl"  # Its folder is created.
    run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r1", partial_path=partial)
    calls = []
    with pytest.raises(ValueError, match="earlier attempt"):
        run_suite(
            config, suite, seed, _counting(seed, calls), FAKE_BASE, "r2", partial_path=partial
        )
    assert calls == []
    assert {line["episode"]["episode_id"][:3] for line in _partial_lines(partial)} == {"r1-"}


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
    assert load_comparison(out, config, suite, seed) == comparison
    assert read_comparison_unchecked(out) == SavedComparison(
        base=comparison.base, candidate=comparison.candidate
    )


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


# Raw and ASCII only: Linux reads a command line as ASCII under the C locale, so the
# reply's characters are written as escapes that Python decodes inside the script.
_NON_ASCII_RUN = r"""
import dataclasses, sys
from pathlib import Path
from tunecheck.sandbox import compare, load_comparison, load_draft_suite
from tunecheck.sandbox import load_seed_state, load_workflow
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, scripted_agent

config = load_workflow("customer_support_v1")
seed = load_seed_state(config)
suite = load_draft_suite("customer_support_v1")
reply = "\u5b8c\u6210 \u2713 listo"
model = lambda case: scripted_agent(case, ideal_calls(seed, case), reply=reply)
candidate = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="a")
out = Path(sys.argv[1])
compare(config, suite, seed, base_model_for_case=model, candidate_model_for_case=model,
        base_settings=FAKE_BASE, candidate_settings=candidate, run_id="r", out_dir=out)
print(ascii(load_comparison(out, config, suite, seed).base.episodes[0].messages[-1].content))
"""


def test_non_ascii_replies_save_under_an_ascii_locale(tmp_path: Path) -> None:
    """Qwen3 can answer in Chinese; a machine whose default encoding is ASCII must still save it."""
    ascii_locale = {"LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    result = subprocess.run(
        [sys.executable, "-c", _NON_ASCII_RUN, str(tmp_path / "c")],
        env={**os.environ, **ascii_locale},
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ascii("完成 ✓ listo")


def _saved(tmp_path: Path) -> Path:
    """Write the regressed fake to a new folder and return it."""
    out = tmp_path / "comparison"
    fake_comparison("regressed", run_id="r1", out_dir=out)
    return out


def _resigned(data: dict[str, Any]) -> dict[str, Any]:
    """Set episodes_sha256 from the episodes, as someone who edits a saved run and recomputes it.

    The digest guards against a mistake, not this (0007): tests that edit a run on purpose
    use it so the check they are about still fires, and the digest tests do not use it.
    """
    data["episodes_sha256"] = episodes_digest([Episode.model_validate(e) for e in data["episodes"]])
    return data


def _edit(
    path: Path,
    change: Callable[[dict[str, Any]], None],
) -> None:
    """Rewrite a saved run after applying change to its JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    _resigned(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_scores_that_do_not_line_up_with_episodes_are_rejected(tmp_path: Path) -> None:
    base = json.loads((_saved(tmp_path) / "base.json").read_text(encoding="utf-8"))
    dropped = {**base, "scores": base["scores"][:-1]}
    swapped = {**base, "scores": [base["scores"][1], base["scores"][0], *base["scores"][2:]]}
    for run in (dropped, swapped):
        with pytest.raises(ValidationError, match="line up"):
            SuiteRun.model_validate(run)


@pytest.mark.parametrize(
    ("part", "field", "value"),
    [
        ("episodes", "precision", "int4"),
        ("episodes", "runtime", "llama.cpp"),
        ("episodes", "thinking_mode", True),
        ("episodes", "seed", 7),
        ("episodes", "adapter_revision", "another-adapter"),
        ("episodes", "suite_revision", "000000000000"),
        ("episodes", "workflow", "it_helpdesk_v1"),
        ("scores", "case_id", "cs-999"),
        ("scores", "scorer_version", "tunecheck.sandbox.scorer@0"),
        ("scores", "episode_status", "max_steps"),
    ],
    ids=lambda value: str(value),
)
def test_an_episode_or_score_that_disagrees_with_its_run_is_rejected(
    tmp_path: Path,
    part: str,
    field: str,
    value: Any,
) -> None:
    candidate = json.loads((_saved(tmp_path) / "candidate.json").read_text(encoding="utf-8"))
    candidate[part][0][field] = value
    with pytest.raises(ValidationError, match="disagrees with its run"):
        SuiteRun.model_validate(_resigned(candidate))


def test_shared_fields_cover_every_field_not_kept_per_arm() -> None:
    per_arm = {
        "schema_version",
        "settings",
        "started_at",
        "finished_at",
        "episodes",
        "scores",
        "episodes_sha256",
    }
    assert set(SuiteRun.model_fields) - set(SHARED) == per_arm


@pytest.mark.parametrize("field", SHARED)
def test_arms_must_share_every_condition(field: str) -> None:
    """Run id, suite, workflow, and scorer are also in every episode, so the run refuses first."""
    comparison = fake_comparison("unchanged", run_id="r1")
    value = getattr(comparison.candidate, field)
    changed = {
        bool: lambda v: not v,
        type(None): lambda v: "0" * 64,
        int: lambda v: v + 1,
        list: lambda v: [*v, "x"],
        dict: lambda v: {**v, "x": "y"},
    }
    candidate = comparison.candidate.model_copy(
        update={field: changed.get(type(value), lambda v: v + "x")(value)}
    )
    with pytest.raises(
        ValidationError, match="differ in|disagrees with its run|its suite's cases|frozen suite"
    ):
        Comparison(base=comparison.base, candidate=candidate)


def test_saved_arms_served_differently_are_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    base = run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r")
    other = dataclasses.replace(CANDIDATE, precision="int4")
    candidate = run_suite(config, suite, seed, _ideal(seed), other, "r")
    with pytest.raises(ValidationError, match="differ in"):
        Comparison(base=base, candidate=candidate)


def test_a_run_must_cover_its_suites_cases_once_each_in_order() -> None:
    """So both arms of a comparison always pair up case by case."""
    run = fake_comparison("unchanged", run_id="r1").candidate
    data = run.model_dump()
    reordered = {**data, "episodes": run.episodes[::-1], "scores": run.scores[::-1]}
    trimmed = {**data, "episodes": run.episodes[:-1], "scores": run.scores[:-1]}
    empty = {**data, "episodes": [], "scores": []}
    for broken in (reordered, trimmed, empty):
        with pytest.raises(ValidationError, match="its suite's cases"):
            SuiteRun.model_validate(_resigned(broken))


def test_an_edited_score_is_caught_by_rescoring(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = _saved(tmp_path)
    load_comparison(out, config, suite, seed)  # Untouched, it loads.

    def hide_a_failure(run: dict[str, Any]) -> None:
        next(
            score
            for score in run["scores"]
            if not score["task_success"] and not score["protected_field_changes"]
        )["task_success"] = True

    _edit(out / "candidate.json", hide_a_failure)
    with pytest.raises(ValueError, match="not what the scorer gives"):
        load_comparison(out, config, suite, seed)


def test_a_run_from_other_inputs_is_refused_on_load(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Another suite, another workflow version, or another starting state (hard rule 5)."""
    out = _saved(tmp_path)
    shorter = Suite(
        workflow=suite.workflow, revision=content_hash(suite.cases[:-1]), cases=suite.cases[:-1]
    )
    with pytest.raises(ValueError, match=r"different conditions, in \['suite_ref'"):
        load_comparison(out, config, shorter, seed)
    with pytest.raises(ValueError, match=r"different conditions, in \['workflow_hash'"):
        load_comparison(out, config.model_copy(update={"task": "Do something else."}), suite, seed)
    older_seed = {**seed, "customers": {**seed["customers"], "C9": {"name": "Gone"}}}
    with pytest.raises(ValueError, match=r"different conditions, in \['seed_state_hash'\]"):
        load_comparison(out, config, suite, older_seed)


@pytest.mark.parametrize(
    ("field", "value"),
    [("suite_frozen", True), ("expected_versions", ["tunecheck.sandbox.expected@0"])],
)
def test_load_checks_every_recorded_condition(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    field: str,
    value: Any,
) -> None:
    """The same check as resume, so the next recorded condition cannot be missed."""
    out = _saved(tmp_path)
    for arm in ("base", "candidate"):
        # A run on a frozen suite must record the digest of its file, so set both together.
        extra = {"suite_file_sha256": "a" * 64} if field == "suite_frozen" else {}
        _edit(out / f"{arm}.json", lambda run, extra=extra: run.update({field: value, **extra}))
    with pytest.raises(ValueError, match=rf"different conditions, in \['{field}'"):
        load_comparison(out, config, suite, seed)


def test_load_refuses_episodes_started_from_another_prompt(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = _saved(tmp_path)
    _edit(out / "base.json", lambda run: run["episodes"][0]["messages"][0].update(content="Old."))
    with pytest.raises(ValueError, match="prompt this code no longer builds"):
        load_comparison(out, config, suite, seed)
    read_comparison_unchecked(out)  # Still readable as saved.


def test_a_run_scored_by_another_scorer_is_read_as_saved_but_never_checked(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """After a scorer change, older results stay readable for the score history."""
    out = _saved(tmp_path)

    def old_scorer(run: dict[str, Any]) -> None:
        run["scorer_version"] = "tunecheck.sandbox.scorer@0"
        for score in run["scores"]:
            score["scorer_version"] = "tunecheck.sandbox.scorer@0"

    def hide_a_failure(run: dict[str, Any]) -> None:
        next(
            score
            for score in run["scores"]
            if not score["task_success"] and not score["protected_field_changes"]
        )["task_success"] = True

    for arm in ("base", "candidate"):
        _edit(out / f"{arm}.json", old_scorer)
    _edit(out / "candidate.json", hide_a_failure)  # What that old scorer said.
    with pytest.raises(ValueError, match="cannot be checked"):
        load_comparison(out, config, suite, seed)
    history = read_comparison_unchecked(out)
    assert history.candidate.scorer_version == "tunecheck.sandbox.scorer@0"
    assert sum(score.task_success for score in history.candidate.scores) == 13  # As saved.


def test_reading_as_saved_still_refuses_a_broken_record(tmp_path: Path) -> None:
    out = _saved(tmp_path)
    _edit(out / "candidate.json", lambda run: run.update(scores=run["scores"][:-1]))
    with pytest.raises(ValidationError, match="line up"):
        read_comparison_unchecked(out)
    out = _saved(tmp_path / "again")
    _edit(out / "candidate.json", lambda run: run.update(max_turns=5))
    with pytest.raises(ValidationError, match="differ in"):
        read_comparison_unchecked(out)

    def keep_every_other_case(run: dict[str, Any]) -> None:
        kept = [i for i, score in enumerate(run["scores"]) if i % 2 == 0]
        for key in ("episodes", "scores"):
            run[key] = [run[key][i] for i in kept]

    out = _saved(tmp_path / "trimmed")
    for arm in ("base", "candidate"):  # The same cases cut from both arms.
        _edit(out / f"{arm}.json", keep_every_other_case)
    with pytest.raises(ValidationError, match="its suite's cases"):
        read_comparison_unchecked(out)


def test_reading_as_saved_does_not_depend_on_todays_prompt_variants(tmp_path: Path) -> None:
    """A run made with a variant the runner later retired still reads."""
    out = _saved(tmp_path)

    def retired_variant(run: dict[str, Any]) -> None:
        run["settings"]["prompt_variant"] = "terse_v0"
        arm = run["settings"]["arm"]
        for episode, score in zip(run["episodes"], run["scores"], strict=True):
            episode["prompt_variant"] = "terse_v0"
            for record in (episode, score):
                record["episode_id"] = record["episode_id"].replace(f"-{arm}-", f"-{arm}-terse_v0-")

    for arm in ("base", "candidate"):
        _edit(out / f"{arm}.json", retired_variant)
    assert read_comparison_unchecked(out).base.settings.prompt_variant == "terse_v0"
