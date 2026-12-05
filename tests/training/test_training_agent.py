"""The training agent's model step explains a job and never changes its outcome."""

import argparse
import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tunecheck.agent_model import ModelCall, ModelServerError, ModelTurn
from tunecheck.training.job import (
    STATE_FILE,
    FakeTrainer,
    JobSpec,
    NotRetryableError,
    run_training_job,
)
from tunecheck.training.training_agent import (
    TOOLS,
    TRAINING_AGENT_VERSION,
    checked_qlora_attempt,
    load_job_state,
    run_and_explain,
    run_training_agent,
)

SPEC = JobSpec(
    job_id="job-1",
    base_model="Qwen/Qwen3-8B",
    base_revision="b968826d9c46dd6066d109eabc6255188de91218",
    dataset_digest="sha256:abc",
    recipe="qlora_checked_v2",
    seed=0,
    total_steps=6,
)
SUBMIT = ("submit_note", {"summary": "Failed once at step 4.", "questions_for_human": ["Retry?"]})


class ScriptedModel:
    """Returns the scripted turns in order and keeps every conversation it was sent."""

    name = "fake-gemma@rev, bf16"

    def __init__(
        self,
        turns: Sequence[ModelTurn | Exception],
    ) -> None:
        self.turns = list(turns)
        self.sent: list[list[Mapping[str, Any]]] = []

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> ModelTurn:
        self.sent.append([dict(m) for m in messages])
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def _turn(
    *calls: tuple[Any, Any],
    tokens: int = 100,
) -> ModelTurn:
    return ModelTurn(
        calls=tuple(ModelCall(f"c{i}", name, args) for i, (name, args) in enumerate(calls)),
        input_tokens=tokens,
        output_tokens=10,
    )


def _job(
    tmp_path: Path,
    error: Exception | None,
) -> dict[str, Any]:
    """Run one real attempt with the fake trainer and return its saved state."""
    trainer = FakeTrainer(fail_at={3: error} if error else None)
    run_training_job(SPEC, trainer, tmp_path, checkpoint_every=2, max_attempts=2)
    return load_job_state(tmp_path)


def test_agent_reads_job_and_attempt_then_submits(tmp_path: Path) -> None:
    state = _job(tmp_path, RuntimeError("CUDA error: device lost"))
    model = ScriptedModel(
        [_turn(("read_job", {})), _turn(("read_attempt", {"attempt": 1})), _turn(SUBMIT)]
    )
    note = run_training_agent(state, 2, model, max_steps=5, max_tokens=10_000)
    assert note.stop_reason == "submitted"
    assert note.summary == "Failed once at step 4."
    assert note.questions_for_human == ("Retry?",)
    assert (note.status, note.failure_kind, note.may_run_again) == ("failed", "error", True)
    assert note.agent_version == TRAINING_AGENT_VERSION
    job_reply = json.loads(model.sent[1][-1]["content"])
    assert job_reply["spec"]["job_id"] == "job-1" and job_reply["steps_done"] == 2
    attempt_reply = json.loads(model.sent[2][-1]["content"])
    assert attempt_reply["outcome"] == "error" and attempt_reply["to_step"] == 2


@pytest.mark.parametrize(
    ("error", "max_attempts", "may_run_again"),
    [
        (None, 2, False),  # done
        (NotRetryableError("example too long"), 3, False),  # fails again
        (RuntimeError("flaky"), 1, False),  # attempts used up
        (RuntimeError("flaky"), 2, True),
    ],
)
def test_outcome_comes_from_code_not_the_model(
    tmp_path: Path,
    error: Exception | None,
    max_attempts: int,
    may_run_again: bool,
) -> None:
    state = _job(tmp_path, error)
    claim = (
        "submit_note",
        {"summary": "It finished and should be retried.", "questions_for_human": []},
    )
    note = run_training_agent(state, max_attempts, ScriptedModel([_turn(claim)]), 3, 10_000)
    assert note.may_run_again is may_run_again
    assert note.status == state["status"]
    assert note.failure_kind == state["failure_kind"]
    prompt = ScriptedModel([_turn(claim)])
    run_training_agent(state, max_attempts, prompt, 3, 10_000)
    words = "another attempt may run" if may_run_again else "no further attempt will run"
    assert words in prompt.sent[0][0]["content"]


def test_bad_tool_calls_are_kept_and_answered_with_an_error(tmp_path: Path) -> None:
    state = _job(tmp_path, RuntimeError("x"))
    model = ScriptedModel(
        [
            _turn(("read_attempt", {"attempt": 5}), ("delete_job", {}), ("read_attempt", "1")),
            _turn(("submit_note", {"summary": "", "questions_for_human": []})),
            _turn(SUBMIT),
        ]
    )
    note = run_training_agent(state, 2, model, 5, 10_000)
    errors = [a.error for a in note.attempts]
    assert errors[0].startswith("attempt must be a whole number from 1 to 1")
    assert "unknown tool" in errors[1]
    assert errors[2].startswith("attempt must be")
    assert errors[3] == "summary must be a non-empty string"
    assert errors[4] is None and len(note.attempts) == 5
    assert note.stop_reason == "submitted"


@pytest.mark.parametrize(
    ("turns", "reason"),
    [
        ([_turn(("read_job", {}))] * 3, "reached the step cap of 3"),
        ([_turn(("read_job", {}), tokens=6_000)] * 3, "reached the token cap of 10000"),
        ([ModelTurn(calls=(), input_tokens=None, output_tokens=None)], "did not report token"),
        ([ModelTurn(input_tokens=1, output_tokens=1, problem="bad reply")], "bad reply"),
        ([ModelServerError("down")], "the model raised"),
    ],
)
def test_loop_stops_with_a_reason_and_no_note(
    tmp_path: Path,
    turns: list[Any],
    reason: str,
) -> None:
    state = _job(tmp_path, None)
    note = run_training_agent(state, 2, ScriptedModel(turns), 3, 10_000)
    assert reason in note.stop_reason
    assert note.summary is None and note.status == "done"


@pytest.mark.parametrize("bad", [0, -1, 1.5, "3", True])
def test_caps_must_be_whole_numbers(tmp_path: Path, bad: Any) -> None:
    state = _job(tmp_path, None)
    for args in ((state, 2, ScriptedModel([]), bad, 100), (state, 2, ScriptedModel([]), 3, bad)):
        with pytest.raises(ValueError):
            run_training_agent(*args)
    with pytest.raises(ValueError, match="max_attempts"):
        run_training_agent(state, bad, ScriptedModel([]), 3, 100)


def test_load_job_state_refuses_missing_and_foreign_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot be read"):
        load_job_state(tmp_path)
    (tmp_path / STATE_FILE).write_text(json.dumps({"state_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a job state"):
        load_job_state(tmp_path)


def test_tools_offer_no_way_to_change_the_job() -> None:
    assert {tool["name"] for tool in TOOLS} == {"read_job", "read_attempt", "submit_note"}
    note_json = run_training_agent(
        {"spec": {"job_id": "j"}, "status": "done", "attempts": 1},
        1,
        ScriptedModel([_turn(SUBMIT)]),
        2,
        1_000,
    ).to_json()
    assert note_json["attempts"][0]["name"] == "submit_note"
    json.dumps(note_json)


def test_a_missing_checkpoint_means_no_further_attempt(tmp_path: Path) -> None:
    state = _job(tmp_path, RuntimeError("flaky"))
    assert state["checkpoint"] is not None
    shutil.rmtree(state["checkpoint"])
    note = run_training_agent(state, 3, ScriptedModel([_turn(SUBMIT)]), 2, 1_000)
    assert note.may_run_again is False
    again = run_training_job(SPEC, FakeTrainer(), tmp_path, checkpoint_every=2, max_attempts=3)
    assert again.ran is False


def test_a_state_with_unknown_fields_never_says_another_attempt_may_run() -> None:
    state = {"spec": {"job_id": "j"}, "status": "failed", "attempts": 0, "extra": 1}
    note = run_training_agent(state, 3, ScriptedModel([_turn(SUBMIT)]), 2, 1_000)
    assert note.may_run_again is False


# The agent runs the job: start_training runs a real job.py attempt with the fake trainer.


def _starter(
    job_dir: Path,
    trainer: FakeTrainer,
    max_attempts: int,
) -> Callable[[], int]:
    def start() -> int:
        result = run_training_job(SPEC, trainer, job_dir, 2, max_attempts)
        return 0 if result.status == "done" else 1

    return start


START = ("start_training", {})


def test_agent_starts_the_job_and_code_records_the_outcome(tmp_path: Path) -> None:
    model = ScriptedModel(
        [_turn(("read_job", {})), _turn(START), _turn(("read_job", {})), _turn(SUBMIT)]
    )
    note = run_and_explain(tmp_path, 2, model, _starter(tmp_path, FakeTrainer(), 2), 6, 10_000)
    assert note.stop_reason == "submitted" and note.status == "done"
    assert [run["exit_code"] for run in note.training_runs] == [0]
    assert note.training_runs[0]["status_after"] == "done"
    assert json.loads(model.sent[1][-1]["content"])["status"] == "not started"
    assert note.to_json()["training_runs"][0]["steps_done_after"] == 6


def test_a_retry_runs_only_when_code_allows_it(tmp_path: Path) -> None:
    trainer = FakeTrainer(fail_at={3: RuntimeError("flaky")})
    model = ScriptedModel([_turn(START), _turn(START), _turn(START), _turn(SUBMIT)])
    note = run_and_explain(tmp_path, 2, model, _starter(tmp_path, trainer, 2), 6, 10_000)
    assert [run["status_after"] for run in note.training_runs] == ["failed", "done"]
    assert note.attempts[2].error.startswith("refused by code: the job is done")
    assert note.status == "done" and note.attempts_used == 2


def test_a_failure_that_would_repeat_is_not_started_again(tmp_path: Path) -> None:
    trainer = FakeTrainer(fail_at={3: NotRetryableError("too long")})
    model = ScriptedModel([_turn(START), _turn(START), _turn(SUBMIT)])
    note = run_and_explain(tmp_path, 3, model, _starter(tmp_path, trainer, 3), 6, 10_000)
    assert len(note.training_runs) == 1
    assert note.attempts[1].error.startswith("refused by code")
    assert (note.status, note.failure_kind, note.may_run_again) == (
        "failed",
        "not_retryable",
        False,
    )


def test_a_model_that_never_starts_trains_nothing(tmp_path: Path) -> None:
    calls: list[int] = []
    note = run_and_explain(
        tmp_path, 2, ScriptedModel([_turn(SUBMIT)]), lambda: calls.append(1) or 0, 3, 1_000
    )
    assert calls == [] and note.training_runs == () and note.status == "not started"


def test_the_agent_cannot_start_more_attempts_than_the_ceiling(tmp_path: Path) -> None:
    trainer = FakeTrainer(fail_at={1: RuntimeError("a"), 3: RuntimeError("b")})
    model = ScriptedModel([_turn(START, START, START), _turn(SUBMIT)])
    note = run_and_explain(tmp_path, 2, model, _starter(tmp_path, trainer, 2), 4, 10_000)
    assert len(note.training_runs) == 2
    assert note.attempts[2].error.startswith("refused by code")
    assert note.status == "failed" and note.may_run_again is False


def test_the_model_is_resumed_even_when_the_attempt_fails(tmp_path: Path) -> None:
    log = tmp_path / "order.txt"
    args = argparse.Namespace(
        dataset=tmp_path / "missing.jsonl",
        license="cc0-1.0",
        heldout_suite=tmp_path / "s.json",
        heldout_templates=tmp_path / "t.json",
        job_dir=tmp_path / "job",
        checkpoint_every=2,
        max_attempts=1,
        pause_model_command=f"echo pause >> {log}",
        resume_model_command=f"echo resume >> {log}",
    )
    exit_code = checked_qlora_attempt(args)()
    assert exit_code != 0
    assert log.read_text().split() == ["pause", "resume"]


def test_a_failed_pause_command_is_recorded_not_raised(tmp_path: Path) -> None:
    args = argparse.Namespace(
        dataset=tmp_path / "d.jsonl",
        license="cc0-1.0",
        heldout_suite=tmp_path / "s.json",
        heldout_templates=tmp_path / "t.json",
        job_dir=tmp_path,
        checkpoint_every=2,
        max_attempts=1,
        pause_model_command="exit 7",
        resume_model_command=None,
    )
    model = ScriptedModel([_turn(START), _turn(SUBMIT)])
    note = run_and_explain(tmp_path, 1, model, checked_qlora_attempt(args), 3, 1_000)
    assert note.training_runs[0]["exit_code"] is None
    assert "CalledProcessError" in note.training_runs[0]["problem"]
    assert note.status == "not started" and note.stop_reason == "submitted"
