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

from tunecheck.contracts import Case, Episode, Message, Suite, ToolSpec, WorkflowConfig
from tunecheck.sandbox import (
    ChatModel,
    Comparison,
    ModelServerError,
    ModelTurn,
    RunSettings,
    compare,
    episodes_digest,
    load_comparison,
    load_draft_suite,
    run_episode,
    run_suite,
)
from tunecheck.sandbox.conditions import run_conditions
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, scripted_agent
from tunecheck.sandbox.partial import append_case, start_partial

CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="adapter-1")
FAULTS = {"cs-004", "cs-005", "cs-006"}
Factory = Callable[[Case], ChatModel]


class _ServerDown:
    """A model whose server is gone, and says so."""

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        raise ModelServerError("connection refused")


class _ModelFault:
    """A model that fails on its own, like a candidate writing a malformed tool call."""

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        raise ValueError("vLLM returned a malformed tool call")


@pytest.fixture
def suite() -> Suite:
    """The committed workflow 1 suite."""
    return load_draft_suite("customer_support_v1")


def _ideal(
    seed: dict[str, Any],
    calls: list[str] | None = None,
    reply: str = "Done.",
) -> Factory:
    """An ideal-agent factory, recording each case it is asked for if calls is given."""

    def factory(case: Case) -> ChatModel:
        if calls is not None:
            calls.append(case.case_id)
        return scripted_agent(case, ideal_calls(seed, case), reply)

    return factory


def _crashes_on(
    seed: dict[str, Any],
    case_id: str,
    reply: str = "Done.",
) -> Factory:
    """A factory that crashes the harness itself when it reaches case_id."""

    def factory(case: Case) -> ChatModel:
        if case.case_id == case_id:
            raise ConnectionError("the harness died")
        return _ideal(seed, reply=reply)(case)

    return factory


def _faulty(
    seed: dict[str, Any],
    crash_at: str | None = None,
) -> Factory:
    """The ideal agent, but the model fails on its own in FAULTS; the harness dies at crash_at."""

    def factory(case: Case) -> ChatModel:
        if case.case_id == crash_at:
            raise ConnectionError("the harness died")
        return _ModelFault() if case.case_id in FAULTS else _ideal(seed)(case)

    return factory


def _compare(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    out: Path | None,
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


def _crash(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    out: Path,
    arm: str = "candidate",
    at: str = "cs-003",
) -> None:
    """Run a comparison into out that crashes the harness in one arm at one case."""
    with pytest.raises(ConnectionError):
        _compare(config, suite, seed, out, **{f"{arm}_model_for_case": _crashes_on(seed, at)})


def _files(out: Path) -> dict[str, bytes]:
    """Every file in a comparison folder, with its contents."""
    return {path.name: path.read_bytes() for path in sorted(out.iterdir())}


def _lines(path: Path) -> list[dict[str, Any]]:
    """Every line of a partial file, split on newlines only, as JSON."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")[:-1]]


def _write_lines(
    path: Path,
    lines: list[dict[str, Any]],
) -> None:
    """Rewrite a partial file from JSON lines."""
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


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
    _crash(config, suite, seed, out)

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
    assert load_comparison(out, config, suite, seed) == resumed


def test_a_crashed_base_resumes_then_runs_the_candidate(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    _crash(config, suite, seed, out, arm="base", at="cs-010")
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
    _crash(config, suite, seed, out)
    (out / "base.partial.jsonl").write_text("left over\n", encoding="utf-8")
    _compare(config, suite, seed, out, resume=True)
    assert sorted(_files(out)) == ["base.json", "candidate.json"]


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
    assert len(_lines(partial)) == 1 + 25  # The header, then each case once.


# ---- Server failures and the model's own failures ----


def test_a_server_failure_is_not_an_episode(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    case = suite.cases[0]
    with pytest.raises(ModelServerError):
        run_episode(config, case, seed, _ServerDown(), FAKE_BASE, suite.revision, "e")
    episode = run_episode(config, case, seed, _ModelFault(), FAKE_BASE, suite.revision, "e")
    assert episode.status == "error" and "malformed tool call" in episode.error


def test_a_server_failure_stops_the_run_and_resume_finishes_it(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    def server_dies_at_cs_004(case: Case) -> ChatModel:
        return _ServerDown() if case.case_id == "cs-004" else _ideal(seed)(case)

    out = tmp_path / "c"
    with pytest.raises(ModelServerError):
        _compare(config, suite, seed, out, candidate_model_for_case=server_dies_at_cs_004)
    *finished, failed = _lines(out / "candidate.partial.jsonl")[1:]
    assert [line["episode"]["case_id"] for line in finished] == ["cs-001", "cs-002", "cs-003"]
    assert failed["server_error"]["case_id"] == "cs-004"  # Counted, but not a finished case.

    calls = []
    resumed = _compare(
        config, suite, seed, out, resume=True, candidate_model_for_case=_ideal(seed, calls)
    )
    assert calls == _after(suite, "cs-004")
    assert resumed.candidate.error_episodes == 0


def test_the_models_own_failures_are_kept_on_resume(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """A crash must not give the candidate a second try at the cases it failed."""
    out = tmp_path / "c"
    with pytest.raises(ConnectionError):
        _compare(
            config,
            suite,
            seed,
            out,
            max_error_episodes=3,
            candidate_model_for_case=_faulty(seed, crash_at="cs-010"),
        )
    calls = []
    resumed = _compare(
        config,
        suite,
        seed,
        out,
        resume=True,
        max_error_episodes=3,
        candidate_model_for_case=_ideal(seed, calls),
    )
    assert calls == _after(suite, "cs-010")  # cs-004 to cs-006 are not run again.
    assert resumed.candidate.error_episodes == 3
    assert "malformed tool call" in (out / "candidate.json").read_text(encoding="utf-8")
    uninterrupted = _compare(
        config,
        suite,
        seed,
        tmp_path / "clean",
        max_error_episodes=3,
        candidate_model_for_case=_faulty(seed),
    )
    assert resumed.candidate.scores == uninterrupted.candidate.scores


@pytest.mark.parametrize(
    ("finished", "error"),
    [
        (False, r"1 of the first 4 episodes \(of 25\) ended in a model error"),
        (True, r"3 of the first 25 episodes \(of 25\) ended in a model error"),
    ],
    ids=["partial arm", "finished arm"],
)
def test_too_many_model_failures_stay_refused_on_resume(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    finished: bool,
    error: str,
) -> None:
    """Both kinds of saved arm follow one rule: failures are kept, and the ceiling applies."""
    out = tmp_path / "c"
    faulty = {"candidate_model_for_case": _faulty(seed)}
    if finished:
        _compare(config, suite, seed, out, max_error_episodes=3, **faulty)
    else:
        with pytest.raises(RuntimeError):
            _compare(config, suite, seed, out, **faulty)
    calls = []
    with pytest.raises(RuntimeError, match=error):
        _compare(
            config, suite, seed, out, resume=True, candidate_model_for_case=_ideal(seed, calls)
        )
    assert calls == []


# ---- Crashes in the middle of a write ----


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
    raw = partial.read_bytes()
    last_line = raw.rstrip(b"\n").rfind(b"\n") + 1
    partial.write_bytes(raw[: (last_line + len(raw)) // 2])  # Half of cs-002's line.

    calls = []
    run = run_suite(
        config, suite, seed, _ideal(seed, calls), FAKE_BASE, "r", partial_path=partial, resume=True
    )
    assert calls == _after(suite, "cs-002")
    assert run.scores == run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r").scores
    assert len(_lines(partial)) == 1 + 25  # The half line is gone, so the file reads cleanly.


def test_a_line_cut_inside_a_character_runs_again(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Qwen can reply in Chinese; a crash can stop a write one byte into a character."""
    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ConnectionError):
        run_suite(
            config,
            suite,
            seed,
            _crashes_on(seed, "cs-003", reply="完成 ✓"),
            FAKE_BASE,
            "r",
            partial_path=partial,
        )
    raw = partial.read_bytes()
    last_line = raw.rstrip(b"\n").rfind(b"\n") + 1
    partial.write_bytes(raw[: raw.index("完".encode(), last_line) + 1])

    calls = []
    run_suite(
        config, suite, seed, _ideal(seed, calls), FAKE_BASE, "r", partial_path=partial, resume=True
    )
    assert calls == _after(suite, "cs-002")


def test_line_separators_in_model_text_do_not_split_a_line(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """JSON keeps U+2028, U+2029, and U+0085 raw; only a newline ends a line."""
    reply = "Done. Anything else? Bye\x85"
    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ConnectionError):
        run_suite(
            config,
            suite,
            seed,
            _crashes_on(seed, "cs-003", reply=reply),
            FAKE_BASE,
            "r",
            partial_path=partial,
        )
    calls = []
    run = run_suite(
        config,
        suite,
        seed,
        _ideal(seed, calls, reply=reply),
        FAKE_BASE,
        "r",
        partial_path=partial,
        resume=True,
    )
    assert calls == _after(suite, "cs-003")
    assert run.episodes[0].messages[-1].content == reply


def test_appending_never_creates_a_partial_file(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """A file made by an append would have no header, so it could never be resumed."""
    run = run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "r")
    missing = tmp_path / "base.partial.jsonl"
    with pytest.raises(FileNotFoundError):
        append_case(missing, run.episodes[0], run.scores[0])
    assert not missing.exists()


def test_a_partial_file_starts_whole_and_never_over_another(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    conditions = run_conditions(config, suite, seed, FAKE_BASE, "r", 20, 50)
    path = tmp_path / "base.partial.jsonl"
    start_partial(path, conditions, datetime.now(UTC))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base.partial.jsonl"]  # No .tmp left.
    assert len(_lines(path)) == 1
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        start_partial(path, conditions, datetime.now(UTC))
    assert path.read_bytes() == before


def test_a_crash_while_writing_the_header_leaves_no_partial_file(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing saved, a resume must start fresh, not find half a header."""

    def write_half_then_die(
        self: Path,
        data: str,
        encoding: str | None = None,
    ) -> None:
        with open(self, "w", encoding=encoding) as handle:
            handle.write(data[: len(data) // 2])
        raise ConnectionError("the harness died")

    path = tmp_path / "base.partial.jsonl"
    conditions = run_conditions(config, suite, seed, FAKE_BASE, "r", 20, 50)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", write_half_then_die)
        with pytest.raises(ConnectionError):
            start_partial(path, conditions, datetime.now(UTC))
    assert not path.exists()
    run = run_suite(
        config, suite, seed, _ideal(seed), FAKE_BASE, "r", partial_path=path, resume=True
    )
    assert len(run.episodes) == 25


# ---- What resume refuses ----


def test_without_resume_an_earlier_attempt_is_never_touched(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    out = tmp_path / "c"
    _crash(config, suite, seed, out)
    before = _files(out)
    with pytest.raises(FileExistsError):
        _compare(config, suite, seed, out)
    assert _files(out) == before


@pytest.mark.parametrize("crashed", ["base", "candidate"])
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
    crashed: str,
) -> None:
    """A crash in base leaves only base's partial file; in candidate, also base.json."""
    if crashed == "base" and "candidate" in change:
        pytest.skip("no saved candidate work for a new adapter to conflict with")
    out = tmp_path / "c"
    _crash(config, suite, seed, out, arm=crashed)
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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("suite_ref", "customer_support_v1@000000000000"),
        ("suite_frozen", True),
        ("scorer_version", "tunecheck.sandbox.scorer@0"),
        ("expected_versions", ["tunecheck.sandbox.expected@0"]),
        ("workflow_hash", "000000000000"),
        ("seed_state_hash", "000000000000"),
    ],
    ids=lambda value: str(value),
)
def test_a_partial_header_from_other_conditions_is_refused_untouched(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    field: str,
    value: Any,
) -> None:
    """Even a half-written last line stays as it was when the resume is refused."""
    out = tmp_path / "c"
    _crash(config, suite, seed, out, arm="base")
    partial = out / "base.partial.jsonl"
    lines = _lines(partial)
    lines[0]["conditions"][field] = value
    if field == "suite_frozen":  # A run on a frozen suite records its file's digest.
        lines[0]["conditions"]["suite_file_sha256"] = "a" * 64
    _write_lines(partial, lines)
    with partial.open("a", encoding="utf-8") as handle:
        handle.write('{"episode": {"case_id": "cs-0')  # A crash cut this append short.
    before = partial.read_bytes()

    with pytest.raises(ValueError, match="different conditions"):
        _compare(config, suite, seed, out, resume=True)
    assert partial.read_bytes() == before


def _tamper_score(lines: list[dict[str, Any]]) -> None:
    lines[1]["score"]["task_success"] = not lines[1]["score"]["task_success"]


def _tamper_case(lines: list[dict[str, Any]]) -> None:
    lines[1]["episode"]["case_id"] = lines[1]["score"]["case_id"] = "cs-999"


def _tamper_settings(lines: list[dict[str, Any]]) -> None:
    lines[1]["episode"]["precision"] = "int4"  # Does not change the score, but is not this run.


def _tamper_prompt(lines: list[dict[str, Any]]) -> None:
    lines[1]["episode"]["messages"][0]["content"] = "An older system prompt."


def _tamper_request(lines: list[dict[str, Any]]) -> None:
    lines[1]["episode"]["messages"][1]["content"] = "Another request."


def _duplicate_case(lines: list[dict[str, Any]]) -> None:
    lines.append(lines[1])


def _drop_header(lines: list[dict[str, Any]]) -> None:
    del lines[0]


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        (_tamper_score, "not what the scorer gives"),
        (_tamper_case, "is not a case of"),
        (_tamper_settings, "disagrees with its run"),
        (_tamper_prompt, "prompt this code no longer builds"),
        (_tamper_request, "prompt this code no longer builds"),
        (_duplicate_case, "twice"),
        (_drop_header, "conditions"),
    ],
    ids=["score", "case", "settings", "prompt", "request", "twice", "no header"],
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
    _crash(config, suite, seed, out)
    partial = out / "candidate.partial.jsonl"
    lines = _lines(partial)
    tamper(lines)
    _write_lines(partial, lines)
    before = partial.read_bytes()

    calls = []
    with pytest.raises(ValueError, match=error):
        _compare(
            config, suite, seed, out, resume=True, candidate_model_for_case=_ideal(seed, calls)
        )
    assert calls == [] and partial.read_bytes() == before


def test_an_empty_partial_file_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    partial = tmp_path / "base.partial.jsonl"
    partial.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="has no header line"):
        run_suite(
            config, suite, seed, _ideal(seed), FAKE_BASE, "r", partial_path=partial, resume=True
        )


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        (lambda base: base["scores"][0].update(task_success=False), "not what the scorer gives"),
        (
            lambda base: base["episodes"][0]["messages"][0].update(content="An older prompt."),
            "prompt this code no longer builds",
        ),
    ],
    ids=["score", "prompt"],
)
def test_a_tampered_finished_arm_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    tamper: Callable[[dict[str, Any]], None],
    error: str,
) -> None:
    out = tmp_path / "c"
    _crash(config, suite, seed, out)
    base = json.loads((out / "base.json").read_text(encoding="utf-8"))
    tamper(base)
    if "episodes" in base:  # Recompute the digest, as someone who edits on purpose could.
        base["episodes_sha256"] = episodes_digest(
            [Episode.model_validate(e) for e in base["episodes"]]
        )
    (out / "base.json").write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        _compare(config, suite, seed, out, resume=True)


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
    _crash(config, suite, seed, out, arm="base")
    resumed_at = datetime.now(UTC)
    resumed = _compare(config, suite, seed, out, resume=True)
    assert resumed.base.started_at < resumed_at <= resumed.candidate.started_at
