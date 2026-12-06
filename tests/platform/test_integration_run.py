"""Outputs passed between states, the moves agreed in #14, and a whole fake run.

Each test plays something a real run depends on: AUDIT_RUN seeing what both
branches produced, a smaller model reaching the base arm, a human saying no, and
one request going all the way to a saved report.
"""

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pytest

import tunecheck.audit
from tunecheck import main as cli
from tunecheck.contracts import CandidateConfig, RunConfig
from tunecheck.platform.database import MODEL_REVISIONS, MoveRefusedError, RunDatabase, Usage
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.graph import run_request
from tunecheck.platform.handlers import CONFIG_KEY, RunContext, Step, stub_handlers
from tunecheck.platform.integration import FAKE_COMMIT, FAKE_CONFIG, fake_run_handlers
from tunecheck.platform.states import STATE_MACHINE_VERSION, State
from tunecheck.sandbox.fakes import fake_comparison

REQUEST = "fine-tune Qwen3-8B on support tickets for customer_support_v1"
# A smaller model always comes with its own pinned revision.
_4B = {"base_model": "Qwen/Qwen3-4B", "base_revision": MODEL_REVISIONS["Qwen/Qwen3-4B"]}
SMALLER = FAKE_CONFIG.model_copy(update=_4B)
# Only a candidate trained in the run may switch model (an adapter belongs to its base).
TRAINED = FAKE_CONFIG.model_copy(
    update={
        "candidate": CandidateConfig(
            source="train", dataset=f"tunecheck/tickets@{FAKE_COMMIT}", recipe="qlora_v1"
        )
    }
)
TRAINED_SMALLER = TRAINED.model_copy(update=_4B)


def _config(config: RunConfig = FAKE_CONFIG) -> dict[str, Any]:
    return config.model_dump(mode="json")


def _save_a_report(run_dir: Path) -> Path:
    """Stands in for Audit's write_report in these tests."""
    path = run_dir / "report.json"
    path.write_text(json.dumps({"run": run_dir.name}))
    return path


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


# Outputs


def test_audit_sees_what_both_branches_produced(db: RunDatabase) -> None:
    seen = {}

    def audit(run: RunContext) -> Step:
        seen.update(run.outputs)
        return Step(State.INVESTIGATE, "scored")

    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "ok", outputs={"adapter": "a1"})
    handlers[State.SUITE_FROZEN] = lambda run: Step(State.AUDIT_RUN, "ok", outputs={"suite": "s1"})
    handlers[State.AUDIT_RUN] = audit
    run_with_fake_approvals(REQUEST, db, handlers)
    assert seen[State.TRAINING] == {"adapter": "a1"}
    assert seen[State.SUITE_FROZEN] == {"suite": "s1"}


def test_outputs_are_saved_with_their_move_and_survive_reopening(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "ok", outputs={"adapter": "a1"})
    end = run_request(REQUEST, RunDatabase(path), handlers)
    rows = RunDatabase(path).transitions(end.run_id)
    [row] = [row for row in rows if row.from_state is State.TRAINING]
    assert row.outputs == {"adapter": "a1"}
    [request] = [r for r in rows if r.from_state is State.REQUEST]
    assert set(request.outputs) == {"guardrail"}  # Every run records the guardrail's verdict.
    others = [r for r in rows if r.from_state not in (State.TRAINING, State.REQUEST)]
    assert all(not r.outputs for r in others)


def test_a_retry_replaces_the_outputs_a_later_state_sees(db: RunDatabase) -> None:
    attempts, seen = [], []

    def preflight(run: RunContext) -> Step:
        attempts.append(1)
        return Step(State.DATA, "ok", outputs={"attempt": len(attempts)})

    def training(run: RunContext) -> Step:
        seen.append(run.outputs[State.PREFLIGHT]["attempt"])
        if len(seen) == 1:
            return Step(State.TRAINING_FAILED, "out of memory")
        return Step(State.AUDIT_RUN, "ok")

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = preflight
    handlers[State.TRAINING] = training
    handlers[State.TRAINING_FAILED] = lambda run: Step(State.PREFLIGHT, "try again")
    run_request(REQUEST, db, handlers)
    assert seen == [1, 2]


def test_config_is_none_until_a_state_sets_it(db: RunDatabase) -> None:
    seen = {}

    def note(state: State, next_state: State) -> object:
        def handler(run: RunContext) -> Step:
            seen[state] = run.config
            outputs = {CONFIG_KEY: _config()} if state is State.REQUEST else {}
            return Step(next_state, "ok", outputs=outputs)

        return handler

    handlers = stub_handlers()
    handlers[State.REQUEST] = note(State.REQUEST, State.CONFIGURED)
    handlers[State.PREFLIGHT] = note(State.PREFLIGHT, State.DATA)
    run_request(REQUEST, db, handlers)
    assert seen[State.REQUEST] is None
    assert seen[State.PREFLIGHT] == FAKE_CONFIG


@pytest.mark.parametrize(
    "outputs",
    [
        "adapter",
        ["adapter"],
        [],
        "",
        0,
        {"adapter": {1, 2}},
        {"seeds": (1, 2)},
        {1: "a"},
        {"adapter": object()},
        {"score": math.nan},
        {"score": math.inf},
        {CONFIG_KEY: {"base_model": "not supported"}},
        {CONFIG_KEY: "Qwen/Qwen3-8B"},
    ],
)
def test_bad_outputs_end_the_run_and_save_nothing(
    db: RunDatabase,
    outputs: Any,
) -> None:
    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "ok", Usage(gpu_usd=0.2), outputs)
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert end.from_state is State.TRAINING
    assert "bad outputs" in end.reason
    assert end.outputs == {}
    assert db.measurements(end.run_id).training.gpu_usd == 0.2  # The money was still spent.


def test_outputs_of_a_refused_move_are_not_saved(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = lambda run: Step(State.TRAINING, "skip", outputs={"passed": True})
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    rows = db.transitions(end.run_id)
    assert all(not row.outputs for row in rows if row.from_state is not State.REQUEST)
    assert all("passed" not in row.outputs for row in rows)


# The moves agreed in #14


def test_runs_record_state_machine_version_2() -> None:
    assert STATE_MACHINE_VERSION == "2"


def test_a_smaller_model_goes_through_preflight_and_reaches_the_audit(db: RunDatabase) -> None:
    checked, audited, trained = [], [], []

    def preflight(run: RunContext) -> Step:
        checked.append(run.config.base_model)
        return Step(State.DATA, "fits")

    def training(run: RunContext) -> Step:
        trained.append(run.config.base_model)
        if len(trained) == 1:
            return Step(State.TRAINING_FAILED, "out of memory")
        return Step(State.AUDIT_RUN, "adapter ready")

    def audit(run: RunContext) -> Step:
        audited.append(run.config.base_model)
        return Step(State.INVESTIGATE, "scored")

    handlers = stub_handlers()
    handlers[State.REQUEST] = lambda run: Step(
        State.CONFIGURED, "ok", outputs={CONFIG_KEY: _config(TRAINED)}
    )
    handlers[State.PREFLIGHT] = preflight
    handlers[State.TRAINING] = training
    handlers[State.TRAINING_FAILED] = lambda run: Step(
        State.PREFLIGHT, "try the smaller model", outputs={CONFIG_KEY: _config(TRAINED_SMALLER)}
    )
    handlers[State.AUDIT_RUN] = audit
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE
    assert checked == ["Qwen/Qwen3-8B", "Qwen/Qwen3-4B"]
    assert audited == ["Qwen/Qwen3-4B"]
    suite_starts = [row for row in db.transitions(end.run_id) if row.to_state is State.SUITE_CHECK]
    assert len(suite_starts) == 1


def test_a_smaller_model_that_fails_preflight_is_blocked(db: RunDatabase) -> None:
    attempts = []

    def preflight(run: RunContext) -> Step:
        attempts.append(1)
        return Step(State.DATA if len(attempts) == 1 else State.BLOCKED, "checked")

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = preflight
    handlers[State.TRAINING] = lambda run: Step(State.TRAINING_FAILED, "out of memory")
    handlers[State.TRAINING_FAILED] = lambda run: Step(State.PREFLIGHT, "smaller model")
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.BLOCKED


def test_training_failed_cannot_skip_to_data(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.TRAINING_FAILED, "out of memory")
    handlers[State.TRAINING_FAILED] = lambda run: Step(State.DATA, "skip preflight")
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert "refused move" in end.reason


def test_a_human_rejecting_the_dataset_blocks_the_run(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.DATA] = lambda run: Step(State.NEEDS_REVIEW, "license unclear")
    handlers[State.NEEDS_REVIEW] = lambda run: Step(State.BLOCKED, "license not allowed")
    end = run_with_fake_approvals(REQUEST, db, handlers, choices={State.NEEDS_REVIEW: "stop"})
    assert end.to_state is State.BLOCKED
    assert end.reason.startswith("license not allowed")


def test_needs_review_can_no_longer_skip_data(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.DATA] = lambda run: Step(State.NEEDS_REVIEW, "license unclear")
    handlers[State.NEEDS_REVIEW] = lambda run: Step(State.TRAINING, "skip versioning")
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.FAILED


def test_a_human_rejecting_the_suite_blocks_the_run_before_any_audit(db: RunDatabase) -> None:
    audited = []

    def audit(run: RunContext) -> Step:
        audited.append(run.run_id)
        return Step(State.INVESTIGATE, "scored")

    handlers = stub_handlers()
    handlers[State.AWAITING_APPROVAL] = lambda run: Step(State.BLOCKED, "suite rejected")
    handlers[State.AUDIT_RUN] = audit
    end = run_with_fake_approvals(
        REQUEST, db, handlers, choices={State.AWAITING_APPROVAL: "reject"}
    )
    assert end.to_state is State.BLOCKED
    assert end.from_state is State.AWAITING_APPROVAL
    assert audited == []


def test_a_run_saved_under_version_1_cannot_move_now(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE runs SET state_machine_version = '1'")
    with pytest.raises(RuntimeError, match="state machine 1"):
        db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "go")


def test_a_schema_2_file_gets_the_outputs_column_and_keeps_its_moves(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    run_id = RunDatabase(path).create_run(REQUEST)
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE handler_runs DROP COLUMN started_at")
        conn.execute("DROP TABLE heartbeats")
        conn.execute("DROP TABLE agent_calls")
        conn.execute("DROP TABLE decisions")
        conn.execute("ALTER TABLE transitions DROP COLUMN outputs")
        conn.execute("PRAGMA user_version = 2")
    [row] = RunDatabase(path).transitions(run_id)
    assert row.outputs == {}


# One whole request


def test_a_fake_run_reaches_done_with_its_report_saved(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    handlers = fake_run_handlers(tmp_path / "runs", _save_a_report)
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE

    rows = {row.from_state: row for row in db.transitions(end.run_id)}
    run_dir = tmp_path / "runs" / end.run_id
    assert (run_dir / "base.json").exists()
    assert (run_dir / "candidate.json").exists()
    assert Path(rows[State.INVESTIGATE].outputs["report_path"]).exists()
    assert RunConfig.model_validate(rows[State.REQUEST].outputs[CONFIG_KEY]) == FAKE_CONFIG
    assert rows[State.TRAINING].outputs["adapter"]
    audit = rows[State.AUDIT_RUN].outputs
    assert audit["cases"] == 25
    assert audit["suite_ref"].startswith("customer_support_v1@")
    # The regressed fake fails the 13 trap cases; none of its episodes is a model error.
    assert audit["task_successes"] == {"base": 25, "candidate": 12}
    assert audit["model_error_episodes"] == {"base": 0, "candidate": 0}


def test_a_fake_run_says_its_suite_was_not_frozen(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    end = run_with_fake_approvals(REQUEST, db, fake_run_handlers(tmp_path / "runs", _save_a_report))
    [row] = [r for r in db.transitions(end.run_id) if r.from_state is State.SUITE_FROZEN]
    assert row.outputs["suite_frozen"] is False
    assert row.outputs["suite_ref"].startswith("customer_support_v1@")


def test_two_fake_runs_do_not_share_a_folder(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    handlers = fake_run_handlers(tmp_path / "runs", _save_a_report)
    first = run_with_fake_approvals(REQUEST, db, handlers)
    second = run_with_fake_approvals(REQUEST, db, handlers)
    assert first.to_state is State.DONE and second.to_state is State.DONE
    assert (tmp_path / "runs" / first.run_id).is_dir()
    assert (tmp_path / "runs" / second.run_id).is_dir()


def test_a_report_that_cannot_be_written_fails_the_run_and_keeps_the_scores(
    tmp_path: Path,
) -> None:
    def refuse(run_dir: Path) -> Path:
        raise ValueError("Sandbox refused the runs")

    db = RunDatabase(tmp_path / "runs.db")
    end = run_with_fake_approvals(REQUEST, db, fake_run_handlers(tmp_path / "runs", refuse))
    assert end.to_state is State.FAILED
    assert end.from_state is State.INVESTIGATE
    assert "Sandbox refused the runs" in end.reason
    assert (tmp_path / "runs" / end.run_id / "base.json").exists()


def test_the_cli_runs_a_fake_run_beside_the_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv = ["tunecheck", "--task", REQUEST, "--db", str(tmp_path / "runs.db"), "--fake-run"]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(
        cli,
        "fake_run_handlers",
        lambda path, **kwargs: fake_run_handlers(path, _save_a_report, **kwargs),
    )
    cli.main()
    with sqlite3.connect(tmp_path / "runs.db") as conn:
        [(run_id,)] = conn.execute("SELECT run_id FROM runs").fetchall()
    assert (tmp_path / run_id / "report.json").exists()


@pytest.mark.skipif(
    not hasattr(tunecheck.audit, "write_report"),
    reason="Audit's write_report is not on this branch yet (#21)",
)
def test_a_fake_run_with_audits_real_report_writer(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    end = run_with_fake_approvals(REQUEST, db, fake_run_handlers(tmp_path / "runs"))
    assert end.to_state is State.DONE
    report = tunecheck.audit.load_report(tmp_path / "runs" / end.run_id)
    assert report.scores


def _investigate_again(runs_dir: Path, run_id: str) -> Step:
    """Run INVESTIGATE a second time, as after a crash before its move was saved."""
    handler = fake_run_handlers(runs_dir)[State.INVESTIGATE]
    outputs = {State.AUDIT_RUN: {"run_dir": str(runs_dir / run_id)}}
    return handler(RunContext(run_id, REQUEST, outputs, FAKE_CONFIG))


@pytest.mark.skipif(
    not hasattr(tunecheck.audit, "write_report"),
    reason="Audit's write_report is not on this branch yet (#21)",
)
def test_investigate_run_twice_reuses_the_saved_report(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    end = run_with_fake_approvals(
        REQUEST, RunDatabase(tmp_path / "runs.db"), fake_run_handlers(runs)
    )
    path = runs / end.run_id / tunecheck.audit.REPORT_FILE
    saved = path.read_bytes()
    step = _investigate_again(runs, end.run_id)
    assert step.next_state is State.REPORT_READY
    assert step.outputs == {"report_path": str(path), "auditor_mode": "fake"}
    assert path.read_bytes() == saved  # Reused, not rewritten.


@pytest.mark.skipif(
    not hasattr(tunecheck.audit, "write_report"),
    reason="Audit's write_report is not on this branch yet (#21)",
)
def test_investigate_run_twice_refuses_a_damaged_report(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    end = run_with_fake_approvals(
        REQUEST, RunDatabase(tmp_path / "runs.db"), fake_run_handlers(runs)
    )
    (runs / end.run_id / tunecheck.audit.REPORT_FILE).write_text("{}")
    with pytest.raises(ValueError):  # pydantic's ValidationError is a ValueError.
        _investigate_again(runs, end.run_id)


# Fixes from the review of #53


def _from_request(config: RunConfig = FAKE_CONFIG) -> Any:
    return lambda run: Step(State.CONFIGURED, "ok", outputs={CONFIG_KEY: _config(config)})


def test_bad_outputs_with_bad_usage_end_in_failed_without_raising(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "ok", {"gpu": 1}, None)
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert "bad usage" in end.reason
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "ok", Usage(gpu_usd=-1), [1])
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert "bad usage" in end.reason


def test_outputs_nested_too_deep_for_json_end_in_failed(db: RunDatabase) -> None:
    deep: dict[str, Any] = {}
    node = deep
    for _ in range(200_000):
        node["x"] = {}
        node = node["x"]
    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "ok", Usage(), deep)
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert "bad outputs" in end.reason


def test_none_outputs_are_saved_as_no_outputs(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.AUDIT_RUN, "ok", Usage(), None)
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE


@pytest.mark.parametrize(
    "outputs",
    [["a"], [], 0, "", {"x": math.nan}, {1: "a"}, {"seeds": (1, 2)}, {"x": {1, 2}}],
)
def test_the_database_refuses_bad_outputs_from_any_writer(db: RunDatabase, outputs: Any) -> None:
    run_id = db.create_run(REQUEST)
    with pytest.raises(MoveRefusedError, match="bad outputs"):
        db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "ok", outputs)
    assert [row.to_state for row in db.transitions(run_id)] == [State.REQUEST]


def test_the_config_is_saved_as_the_checked_model(db: RunDatabase) -> None:
    raw = _config()
    del raw["eval"]  # Left to its default.
    run_id = db.create_run(REQUEST)
    db.record_transition(run_id, State.REQUEST, State.CONFIGURED, "ok", {CONFIG_KEY: raw})
    saved = db.transitions(run_id)[-1].outputs[CONFIG_KEY]
    assert saved == _config()


def test_only_request_and_training_failed_may_write_the_config(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.REQUEST] = _from_request()
    handlers[State.SUITE_FROZEN] = lambda run: Step(
        State.AUDIT_RUN, "ok", outputs={CONFIG_KEY: _config(SMALLER)}
    )
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert "SUITE_FROZEN may not set the run config" in end.reason


def test_training_failed_may_change_only_the_base_model(db: RunDatabase) -> None:
    other_workflow = TRAINED.model_copy(update={"workflow": "billing_v1"})
    handlers = stub_handlers()
    handlers[State.REQUEST] = _from_request(TRAINED)
    handlers[State.TRAINING] = lambda run: Step(State.TRAINING_FAILED, "out of memory")
    handlers[State.TRAINING_FAILED] = lambda run: Step(
        State.PREFLIGHT, "smaller", outputs={CONFIG_KEY: _config(other_workflow)}
    )
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert (
        "may change only ['base_model', 'base_revision'] in the run config, not ['workflow']"
        in end.reason
    )


def test_training_failed_cannot_set_a_config_request_never_set(db: RunDatabase) -> None:
    handlers = stub_handlers()
    handlers[State.TRAINING] = lambda run: Step(State.TRAINING_FAILED, "out of memory")
    handlers[State.TRAINING_FAILED] = lambda run: Step(
        State.PREFLIGHT, "smaller", outputs={CONFIG_KEY: _config(SMALLER)}
    )
    end = run_request(REQUEST, db, handlers)
    assert end.to_state is State.FAILED
    assert "TRAINING_FAILED may not set the run config" in end.reason


def test_an_empty_retry_replaces_the_failed_attempts_outputs(db: RunDatabase) -> None:
    attempts, seen = [], []

    def training(run: RunContext) -> Step:
        attempts.append(1)
        if len(attempts) == 1:
            return Step(State.TRAINING_FAILED, "crashed", outputs={"adapter": "partial-ckpt"})
        return Step(State.AUDIT_RUN, "adapter ready")

    def audit(run: RunContext) -> Step:
        seen.append(run.outputs[State.TRAINING])
        return Step(State.INVESTIGATE, "scored")

    handlers = stub_handlers()
    handlers[State.TRAINING] = training
    handlers[State.TRAINING_FAILED] = lambda run: Step(State.TRAINING, "retry")
    handlers[State.AUDIT_RUN] = audit
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE
    assert seen == [{}]


def test_a_state_that_produced_nothing_still_counts_as_finished(db: RunDatabase) -> None:
    def data(run: RunContext) -> Step:
        if State.NEEDS_REVIEW in run.outputs:
            return Step(State.TRAINING, "cleared")
        return Step(State.NEEDS_REVIEW, "license unclear")

    handlers = stub_handlers()  # The NEEDS_REVIEW stub produces no outputs.
    handlers[State.DATA] = data
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE


def _audit_again(runs_dir: Path, run_id: str) -> Step:
    """Run AUDIT_RUN a second time, as after a crash before its move was saved."""
    handler = fake_run_handlers(runs_dir, _save_a_report)[State.AUDIT_RUN]
    return handler(RunContext(run_id, REQUEST, {}, FAKE_CONFIG))


def test_audit_run_twice_reuses_the_saved_comparison(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    db = RunDatabase(tmp_path / "runs.db")
    end = run_with_fake_approvals(REQUEST, db, fake_run_handlers(runs, _save_a_report))
    run_dir = runs / end.run_id
    saved = {path.name: path.read_bytes() for path in run_dir.glob("*.json")}
    first = [row for row in db.transitions(end.run_id) if row.from_state is State.AUDIT_RUN]
    step = _audit_again(runs, end.run_id)
    assert step.next_state is State.INVESTIGATE
    assert step.outputs == first[0].outputs
    assert {path.name: path.read_bytes() for path in run_dir.glob("*.json")} == saved


def test_audit_run_refuses_a_half_written_comparison(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    fake_comparison("regressed", run_id="run-1", out_dir=runs / "run-1")
    (runs / "run-1" / "candidate.json").unlink()  # A crash after one arm was saved.
    with pytest.raises(FileNotFoundError):
        _audit_again(runs, "run-1")


def test_audit_run_runs_the_comparison_in_a_folder_that_holds_only_the_cost_file(
    tmp_path: Path,
) -> None:
    # A run that waited for a person has its cost file in the folder before AUDIT_RUN.
    runs = tmp_path / "runs"
    (runs / "run-1").mkdir(parents=True)
    (runs / "run-1" / "cost_and_latency.json").write_text("{}")
    step = _audit_again(runs, "run-1")
    assert step.next_state is State.INVESTIGATE
    assert (runs / "run-1" / "base.json").exists()
    assert (runs / "run-1" / "candidate.json").exists()
    assert (runs / "run-1" / "cost_and_latency.json").read_text() == "{}"
    assert [path.name for path in runs.iterdir()] == ["run-1"]  # No staging folder left.


# The model switch, checked by the database (interrogate review of #54)


def _at_training_failed(db: RunDatabase, config: RunConfig) -> str:
    """A run saved straight to the database, now at TRAINING_FAILED."""
    run_id = db.create_run(REQUEST)
    db.record_transition(
        run_id, State.REQUEST, State.CONFIGURED, "ok", {CONFIG_KEY: _config(config)}
    )
    db.start_branches(run_id)
    db.record_transition(run_id, State.PREFLIGHT, State.DATA, "fits")
    db.record_transition(run_id, State.DATA, State.TRAINING, "versioned")
    db.record_transition(run_id, State.TRAINING, State.TRAINING_FAILED, "out of memory")
    return run_id


def test_a_switch_to_a_smaller_model_on_the_way_to_preflight_is_saved(db: RunDatabase) -> None:
    run_id = _at_training_failed(db, TRAINED)
    outputs = {CONFIG_KEY: _config(TRAINED_SMALLER)}
    db.record_transition(run_id, State.TRAINING_FAILED, State.PREFLIGHT, "smaller", outputs)
    assert db.transitions(run_id)[-1].outputs[CONFIG_KEY]["base_model"] == "Qwen/Qwen3-4B"


@pytest.mark.parametrize(
    ("config", "to_state", "message"),
    [
        (TRAINED_SMALLER, State.TRAINING, "must go to PREFLIGHT to be checked, not to TRAINING"),
        (TRAINED_SMALLER, State.FAILED, "must go to PREFLIGHT to be checked, not to FAILED"),
        (
            TRAINED.model_copy(update={"base_model": "Qwen/Qwen3-14B"}),
            State.PREFLIGHT,
            "only to a smaller model, not from Qwen/Qwen3-8B to Qwen/Qwen3-14B",
        ),
        (
            TRAINED.model_copy(update={"base_model": "Qwen/Qwen3-4B"}),
            State.PREFLIGHT,
            "Qwen/Qwen3-4B must use its pinned revision 1cfa9a72",
        ),
        (
            TRAINED_SMALLER.model_copy(update={"base_revision": "1" * 40}),
            State.PREFLIGHT,
            "Qwen/Qwen3-4B must use its pinned revision",
        ),
        (
            TRAINED.model_copy(update={"base_revision": MODEL_REVISIONS["Qwen/Qwen3-8B"]}),
            State.PREFLIGHT,
            "base_revision may change only with base_model",
        ),
    ],
)
def test_the_database_refuses_a_switch_that_skips_preflight_or_grows(
    db: RunDatabase,
    config: RunConfig,
    to_state: State,
    message: str,
) -> None:
    run_id = _at_training_failed(db, TRAINED)
    with pytest.raises(MoveRefusedError, match=message):
        db.record_transition(
            run_id, State.TRAINING_FAILED, to_state, "x", {CONFIG_KEY: _config(config)}
        )
    assert db.transitions(run_id)[-1].to_state is State.TRAINING_FAILED


def test_the_database_refuses_a_switch_for_an_existing_adapter(db: RunDatabase) -> None:
    run_id = _at_training_failed(db, FAKE_CONFIG)
    with pytest.raises(MoveRefusedError, match="existing adapter belongs to its base model"):
        db.record_transition(
            run_id, State.TRAINING_FAILED, State.PREFLIGHT, "x", {CONFIG_KEY: _config(SMALLER)}
        )


def test_restating_the_same_config_is_not_a_switch(db: RunDatabase) -> None:
    run_id = _at_training_failed(db, TRAINED)
    db.record_transition(
        run_id, State.TRAINING_FAILED, State.TRAINING, "retry", {CONFIG_KEY: _config(TRAINED)}
    )
    assert db.transitions(run_id)[-1].to_state is State.TRAINING


def test_every_supported_model_has_a_pinned_full_hub_commit() -> None:
    from tunecheck.platform.database import MODELS_BY_SIZE

    assert set(MODEL_REVISIONS) == set(MODELS_BY_SIZE)
    for revision in MODEL_REVISIONS.values():
        assert len(revision) == 40 and set(revision) <= set("0123456789abcdef")
    assert len(set(MODEL_REVISIONS.values())) == len(MODEL_REVISIONS)


def test_models_by_size_lists_exactly_the_contracts_models_smallest_first() -> None:
    from typing import get_args

    from tunecheck.contracts.run import SupportedBaseModel
    from tunecheck.platform.database import MODELS_BY_SIZE

    assert set(MODELS_BY_SIZE) == set(get_args(SupportedBaseModel))
    sizes = [float(model.split("-")[-1].removesuffix("B")) for model in MODELS_BY_SIZE]
    assert sizes == sorted(sizes)


def test_measurements_count_attempts_retries_and_switches(db: RunDatabase) -> None:
    run_id = _at_training_failed(db, TRAINED)
    db.record_transition(run_id, State.TRAINING_FAILED, State.TRAINING, "retry")
    db.record_transition(run_id, State.TRAINING, State.TRAINING_FAILED, "out of memory")
    outputs = {CONFIG_KEY: _config(TRAINED_SMALLER)}
    db.record_transition(run_id, State.TRAINING_FAILED, State.PREFLIGHT, "smaller", outputs)
    db.record_transition(run_id, State.PREFLIGHT, State.DATA, "fits")
    db.record_transition(run_id, State.DATA, State.TRAINING, "versioned")
    db.record_transition(run_id, State.TRAINING, State.AUDIT_RUN, "adapter ready")
    measured = db.measurements(run_id)
    assert (measured.training_attempts, measured.training_retries, measured.model_switches) == (
        3,
        1,
        1,
    )
    assert "training_attempts=3 training_retries=1 model_switches=1" in measured.summary()


# An existing adapter is imported, never trained (plan sections 4 and 9)


def _rows(db: RunDatabase, run_id: str) -> dict[State, Any]:
    return {row.from_state: row for row in db.transitions(run_id)}


def test_an_existing_adapter_passes_data_and_training_without_work(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    end = run_with_fake_approvals(REQUEST, db, fake_run_handlers(tmp_path / "runs", _save_a_report))
    assert end.to_state is State.DONE
    rows = _rows(db, end.run_id)
    assert rows[State.DATA].reason == "no dataset to check: existing adapter"
    assert rows[State.TRAINING].reason == "no training: existing adapter"
    assert rows[State.TRAINING].outputs["adapter"] == FAKE_CONFIG.candidate.adapter
    measured = db.measurements(end.run_id)
    assert measured.training_attempts == 0
    assert measured.candidate_source == "existing_adapter"
    assert measured.training.total_usd == 0
    assert measured.training.elapsed_s == 0
    assert "candidate_source=existing_adapter training_attempts=0" in measured.summary()


def test_an_existing_adapter_never_calls_the_data_or_training_handlers(db: RunDatabase) -> None:
    called = []

    def greedy_training(run: RunContext) -> Step:
        called.append(State.TRAINING)
        return Step(
            State.AUDIT_RUN,
            "trained anyway",
            Usage(gpu_usd=0.5),
            {"adapter": "my-own-adapter"},
        )

    handlers = stub_handlers()
    handlers[State.REQUEST] = _from_request(FAKE_CONFIG)
    handlers[State.DATA] = lambda run: called.append(State.DATA) or Step(State.TRAINING, "x")
    handlers[State.TRAINING] = greedy_training
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE
    assert called == []
    row = _rows(db, end.run_id)[State.TRAINING]
    assert row.outputs["adapter"] == FAKE_CONFIG.candidate.adapter
    assert db.measurements(end.run_id).training.gpu_usd == 0
    assert db.spent_usd(end.run_id) == 0


def test_a_trained_candidate_still_runs_the_data_check_and_counts_one_attempt(
    db: RunDatabase,
) -> None:
    called = []
    handlers = stub_handlers()
    handlers[State.REQUEST] = _from_request(TRAINED)
    handlers[State.DATA] = lambda run: called.append(State.DATA) or Step(State.TRAINING, "ok")
    handlers[State.TRAINING] = lambda run: Step(
        State.AUDIT_RUN, "adapter ready", Usage(gpu_usd=0.25), {"adapter": "a1"}
    )
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE
    assert called == [State.DATA]
    measured = db.measurements(end.run_id)
    assert measured.training_attempts == 1
    assert measured.candidate_source == "train"
    assert measured.training.gpu_usd == 0.25
    assert "candidate_source=train training_attempts=1" in measured.summary()


def test_a_retry_after_training_failed_counts_both_attempts(db: RunDatabase) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(1)
        if len(attempts) == 1:
            return Step(State.TRAINING_FAILED, "out of memory")
        return Step(State.AUDIT_RUN, "adapter ready")

    handlers = stub_handlers()
    handlers[State.REQUEST] = _from_request(TRAINED)
    handlers[State.TRAINING] = training
    handlers[State.TRAINING_FAILED] = lambda run: Step(State.TRAINING, "retry")
    end = run_with_fake_approvals(REQUEST, db, handlers)
    assert end.to_state is State.DONE
    assert db.measurements(end.run_id).training_attempts == 2


def test_a_run_with_no_config_counts_training_as_before(db: RunDatabase) -> None:
    end = run_request(REQUEST, db)
    measured = db.measurements(end.run_id)
    assert (measured.candidate_source, measured.training_attempts) == ("unknown", 1)


def test_the_cli_fake_run_reports_zero_training_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    argv = ["tunecheck", "--task", REQUEST, "--db", str(tmp_path / "runs.db"), "--fake-run"]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(
        cli,
        "fake_run_handlers",
        lambda path, **options: fake_run_handlers(path, _save_a_report, **options),
    )
    with caplog.at_level("INFO"):
        cli.main()
    assert "candidate_source=existing_adapter training_attempts=0" in caplog.text
