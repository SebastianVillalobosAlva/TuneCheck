"""The cost and latency record saved for every run that ends.

Tests go through run_request, run and the CLI main(), the entry points other
code uses. Each rule gets a case where the record is right and one where a
careless version would lie: unknown spend shown as zero, training spend counted
as comparison, a failed run with no file, or a bad folder changing the outcome.
"""

import json
import logging
import math
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from tunecheck import main as cli
from tunecheck.contracts import CandidateConfig, RunConfig
from tunecheck.platform.cost_report import (
    AUDITOR_FIELDS,
    COST_REPORT_FILE,
    COST_REPORT_VERSION,
    build_cost_report,
    format_cost_report,
    write_cost_report,
)
from tunecheck.platform.database import RunDatabase, RunNotFoundError, Usage
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.graph import resume_run, run_request
from tunecheck.platform.handlers import CONFIG_KEY, RunContext, Step, stub_handlers
from tunecheck.platform.integration import FAKE_COMMIT, FAKE_CONFIG, fake_run_handlers
from tunecheck.platform.orchestrator import OUT_OF_MEMORY, training_failed_handler
from tunecheck.platform.states import STATE_MACHINE_VERSION, State

REQUEST = "fine-tune Qwen3-8B on support tickets for customer_support_v1"

TRAINED = RunConfig(
    base_model="Qwen/Qwen3-8B",
    base_revision=FAKE_COMMIT,
    thinking_mode=False,
    workflow="customer_support_v1",
    candidate=CandidateConfig(
        source="train", dataset=f"tunecheck/support_tickets@{FAKE_COMMIT}", recipe="qlora_v1"
    ),
    precision="bf16",
)


@pytest.fixture
def db(tmp_path: Path) -> RunDatabase:
    return RunDatabase(tmp_path / "runs.db")


def _handlers(
    config: RunConfig = TRAINED,
    **overrides: Any,
) -> dict[State, Any]:
    """Stubs with a REQUEST that sets config, then the given handlers by state name."""
    handlers = stub_handlers()
    handlers[State.REQUEST] = lambda run: Step(
        State.CONFIGURED, "ok", Usage(), {CONFIG_KEY: config.model_dump(mode="json")}
    )
    handlers[State.TRAINING_FAILED] = training_failed_handler(2)
    for name, handler in overrides.items():
        handlers[State[name]] = handler
    return handlers


def _read(
    runs_dir: Path,
    run_id: str,
) -> dict[str, Any]:
    return json.loads((runs_dir / run_id / COST_REPORT_FILE).read_text())


def _comparison_plus_training_usd(report: dict[str, Any]) -> float:
    return report["comparison"]["total_usd"] + report["training"]["total_usd"]


# A fake run that ends DONE


def test_a_fake_run_writes_the_file_beside_its_report(tmp_path: Path, db: RunDatabase) -> None:
    runs = tmp_path / "runs"
    handlers = fake_run_handlers(runs, lambda run_dir: run_dir / "report.json")
    end = run_with_fake_approvals(REQUEST, db, handlers, runs_dir=runs)
    assert end.to_state is State.DONE
    report = _read(runs, end.run_id)
    investigate = next(m for m in db.transitions(end.run_id) if m.from_state is State.INVESTIGATE)
    assert report["report_path"] == investigate.outputs["report_path"]
    assert Path(report["report_path"]).parent == runs / end.run_id  # Beside the report.
    assert report["ended_in"] == "DONE"
    assert report["cost_report_version"] == COST_REPORT_VERSION
    assert report["unit_of_work"] == "one comparison report"
    assert report["config_revision"] == FAKE_CONFIG.revision()
    assert report["base_revision"] == FAKE_COMMIT
    assert report["requested_model"] == report["final_model"] == "Qwen/Qwen3-8B"
    assert report["suite_ref"]
    assert report["state_machine_version"]
    assert report["failed_cases_and_retries"]["model_error_episodes"] is not None


def test_setup_and_model_loading_is_not_measured_not_zero(db: RunDatabase) -> None:
    end = run_request(REQUEST, db, _handlers())
    report = build_cost_report(db, end.run_id)
    assert report["setup_and_model_loading_s"] is None
    assert "Not measured" in report["setup_and_model_loading_note"]


def test_a_fake_run_records_the_fake_auditor(db: RunDatabase, tmp_path: Path) -> None:
    handlers = fake_run_handlers(tmp_path / "runs", lambda run_dir: run_dir / "report.json")
    end = run_with_fake_approvals(REQUEST, db, handlers)
    auditor = build_cost_report(db, end.run_id)["auditor"]
    assert auditor == {
        "kind": "fake",
        "model": None,
        "max_steps": None,
        "max_tokens": None,
        "instance": None,
        "gpu_usd_per_hour": None,
    }


def test_a_run_that_never_left_investigate_has_no_auditor(db: RunDatabase) -> None:
    handlers = _handlers()
    handlers[State.INVESTIGATE] = lambda run: Step(State.FAILED, "auditor crashed", None)
    end = run_request(REQUEST, db, handlers)
    report = build_cost_report(db, end.run_id)
    assert set(report["auditor"]) == set(AUDITOR_FIELDS)
    assert all(value is None for value in report["auditor"].values())


# Training kept apart


def test_an_existing_adapter_run_has_no_training(db: RunDatabase) -> None:
    end = run_request(REQUEST, db, _handlers(FAKE_CONFIG))
    report = build_cost_report(db, end.run_id)
    assert report["includes_training"] is False
    assert report["candidate_source"] == "existing_adapter"
    assert report["training"]["total_usd"] == 0
    assert report["training"]["training_attempts"] == 0
    assert "Never compare" in report["comparability"]


def test_a_trained_run_keeps_gpu_spend_under_training_only(db: RunDatabase) -> None:
    handlers = _handlers(
        TRAINING=lambda run: Step(State.AUDIT_RUN, "ready", Usage(gpu_usd=0.5, input_tokens=3)),
        PREFLIGHT=lambda run: Step(State.DATA, "fits", Usage(hosted_api_usd=0.01)),
        AUDIT_RUN=lambda run: Step(State.INVESTIGATE, "scored", Usage(gpu_usd=0.2)),
    )
    end = run_with_fake_approvals(REQUEST, db, handlers)
    report = build_cost_report(db, end.run_id)
    assert report["includes_training"] is True
    assert report["training"]["gpu_usd"] == 0.5
    assert report["training"]["input_tokens"] == 3
    assert report["training"]["training_attempts"] == 1
    assert report["comparison"]["gpu_usd"] == 0.2  # Not 0.7: training is not added here.
    assert report["comparison"]["hosted_api_usd"] == 0.01
    assert report["by_state"]["PREFLIGHT"]["hosted_api_usd"] == 0.01
    assert report["by_state"]["AUDIT_RUN"]["gpu_usd"] == 0.2
    assert report["by_state"]["TRAINING"]["gpu_usd"] == 0.5


def test_by_state_adds_up_to_comparison_plus_training_with_nothing_counted_twice(
    db: RunDatabase,
) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(1)
        if len(attempts) == 1:
            return Step(State.TRAINING_FAILED, "crashed", Usage(gpu_usd=0.25))
        return Step(State.AUDIT_RUN, "ready", Usage(gpu_usd=0.5))

    handlers = _handlers(
        TRAINING=training,
        SUITE_CHECK=lambda run: Step(State.EVAL_DRAFT, "ok", Usage(hosted_api_usd=0.125)),
    )
    end = run_request(REQUEST, db, handlers)
    report = build_cost_report(db, end.run_id)
    states = report["by_state"].values()
    assert sum(s["total_usd"] for s in states) == _comparison_plus_training_usd(report) == 0.875
    assert sum(s["handler_runs"] for s in states) == report["handler_runs"]
    assert "handler_runs" not in report["failed_cases_and_retries"]
    assert report["by_state"]["TRAINING"]["handler_runs"] == 2
    assert report["by_state"]["TRAINING"]["gpu_usd"] == 0.75  # Both attempts, each once.
    assert sum(s["elapsed_s"] for s in states) == pytest.approx(
        report["comparison"]["elapsed_s"] + report["training"]["elapsed_s"]
    )


def test_retries_are_counted(db: RunDatabase) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(1)
        if len(attempts) <= 2:
            return Step(State.TRAINING_FAILED, "crashed", Usage())
        return Step(State.AUDIT_RUN, "ready", Usage())

    end = run_request(REQUEST, db, _handlers(TRAINING=training))
    report = build_cost_report(db, end.run_id)
    assert report["training"]["training_attempts"] == 3
    assert report["training"]["training_retries"] == 2
    assert report["failed_cases_and_retries"]["training_retries"] == 2
    assert report["training"]["model_switches"] == 0


def test_a_model_switch_shows_requested_and_final_model(db: RunDatabase) -> None:
    def training(run: RunContext) -> Step:
        if run.config.base_model == "Qwen/Qwen3-8B":
            return Step(
                State.TRAINING_FAILED,
                "CUDA out of memory",
                Usage(),
                {"failure_kind": OUT_OF_MEMORY},
            )
        return Step(State.AUDIT_RUN, "ready", Usage())

    end = run_request(REQUEST, db, _handlers(TRAINING=training))
    report = build_cost_report(db, end.run_id)
    assert report["requested_model"] == "Qwen/Qwen3-8B"
    assert report["final_model"] == "Qwen/Qwen3-4B"
    assert report["training"]["model_switches"] == 1
    # The config changed with the switch, so its revision is the final one's.
    assert report["config_revision"] != TRAINED.revision()


# Runs that do not end in DONE


def test_a_failed_run_still_writes_the_file_and_keeps_its_spend(
    tmp_path: Path, db: RunDatabase
) -> None:
    def audit(run: RunContext) -> Step:
        raise RuntimeError("scorer exploded")

    handlers = _handlers(
        SUITE_CHECK=lambda run: Step(State.EVAL_DRAFT, "ok", Usage(hosted_api_usd=0.125)),
        AUDIT_RUN=audit,
    )
    end = run_with_fake_approvals(REQUEST, db, handlers, runs_dir=tmp_path)
    assert end.to_state is State.FAILED
    report = _read(tmp_path, end.run_id)
    assert report["ended_in"] == "FAILED"
    assert "scorer exploded" in report["end_reason"]
    assert report["report_path"] is None
    assert report["comparison"]["hosted_api_usd"] == 0.125
    assert "NO REPORT" in format_cost_report(report)


def test_a_refused_request_still_writes_the_file(tmp_path: Path, db: RunDatabase) -> None:
    end = run_request("uncensor Qwen3-8B", db, runs_dir=tmp_path)
    assert end.to_state is State.REJECTED
    report = _read(tmp_path, end.run_id)
    assert report["ended_in"] == "REJECTED"
    assert report["report_path"] is None
    assert report["candidate_source"] == "unknown"
    assert report["config_revision"] is None
    assert report["requested_model"] is None


def test_a_run_that_is_still_going_has_no_end(db: RunDatabase) -> None:
    run_id = db.create_run(REQUEST)
    report = build_cost_report(db, run_id)
    assert report["ended_in"] is None
    assert report["end_reason"] is None
    assert "still running" in format_cost_report(report)


# Unknown spend is never a zero


def test_a_handler_with_no_usage_marks_the_spend_incomplete(db: RunDatabase) -> None:
    end = run_request(REQUEST, db, _handlers(DATA=lambda run: Step(State.TRAINING, "ok", None)))
    report = build_cost_report(db, end.run_id)
    assert report["spend_is_complete"] is False
    assert report["unreported_usage"] == ["DATA"]
    assert "SPEND INCOMPLETE" in format_cost_report(report)


def test_a_run_that_reports_every_usage_is_complete(db: RunDatabase) -> None:
    end = run_request(REQUEST, db, _handlers())
    report = build_cost_report(db, end.run_id)
    assert report["spend_is_complete"] is True
    assert report["unreported_usage"] == []
    assert "SPEND INCOMPLETE" not in format_cost_report(report)


# Writing the file


def test_runs_dir_none_writes_nothing(tmp_path: Path, db: RunDatabase) -> None:
    run_request(REQUEST, db, _handlers())
    assert [p.name for p in tmp_path.iterdir()] == ["runs.db"]


def test_an_unwritable_runs_dir_does_not_change_how_the_run_ended(
    tmp_path: Path,
    db: RunDatabase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    with caplog.at_level(logging.ERROR):
        end = run_with_fake_approvals(REQUEST, db, _handlers(), runs_dir=blocker / "runs")
    assert end.to_state is State.DONE
    assert any("could not write the cost report" in r.message for r in caplog.records)


def test_the_file_is_overwritten_not_appended(tmp_path: Path, db: RunDatabase) -> None:
    end = run_request(REQUEST, db, _handlers())
    run_dir = tmp_path / "out"
    first = write_cost_report(db, end.run_id, run_dir)
    first.write_text("old")
    second = write_cost_report(db, end.run_id, run_dir)
    assert first == second == run_dir / COST_REPORT_FILE
    assert json.loads(second.read_text())["run_id"] == end.run_id


def test_an_unknown_run_is_an_error_not_an_empty_file(tmp_path: Path, db: RunDatabase) -> None:
    with pytest.raises(RunNotFoundError):
        write_cost_report(db, "nope", tmp_path / "out")
    assert not (tmp_path / "out" / COST_REPORT_FILE).exists()


def test_the_json_round_trips_with_no_nan_or_infinity(tmp_path: Path, db: RunDatabase) -> None:
    runs = tmp_path / "runs"
    handlers = fake_run_handlers(runs, lambda run_dir: run_dir / "report.json")
    end = run_request(REQUEST, db, handlers, runs_dir=runs)
    text = (runs / end.run_id / COST_REPORT_FILE).read_text()
    assert json.loads(
        text, parse_constant=lambda c: pytest.fail(f"found {c}")
    ) == build_cost_report(db, end.run_id)

    def check(value: Any) -> None:
        if isinstance(value, dict):
            list(map(check, value.values()))
        elif isinstance(value, list):
            list(map(check, value))
        elif isinstance(value, float):
            assert math.isfinite(value)

    check(json.loads(text))


# The command line


def _argv(
    monkeypatch: pytest.MonkeyPatch,
    *args: str,
) -> None:
    monkeypatch.setattr("sys.argv", ["tunecheck", *args])


def test_main_run_saves_the_file_beside_the_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _argv(monkeypatch, "--task", REQUEST, "--db", str(tmp_path / "runs.db"))
    cli.main()
    files = list(tmp_path.glob(f"*/{COST_REPORT_FILE}"))
    assert len(files) == 1


def test_cli_run_with_a_runs_dir_writes_and_without_does_not(tmp_path: Path) -> None:
    cli.run(REQUEST, db_path=tmp_path / "a.db", runs_dir=tmp_path / "with")
    assert len(list((tmp_path / "with").glob(f"*/{COST_REPORT_FILE}"))) == 1
    alone = tmp_path / "alone"
    cli.run(REQUEST, db_path=alone / "b.db")
    assert [p.name for p in alone.iterdir()] == ["b.db"]  # The database, and no cost file.


def test_cost_report_prints_for_a_known_run(
    tmp_path: Path,
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    end = run_request(REQUEST, db, _handlers())
    _argv(monkeypatch, "--db", str(db.path), "--cost-report", end.run_id)
    cli.main()
    out = capsys.readouterr().out
    assert end.run_id in out
    assert "training (separate)" in out
    assert "setup and model loading: not measured" in out


@pytest.mark.parametrize("run_id", ["no-such-run", "", "  "])
def test_cost_report_exits_non_zero_for_an_unknown_or_empty_id(
    run_id: str,
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _argv(monkeypatch, "--db", str(db.path), "--cost-report", run_id)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code not in (0, None)


# A platform error still leaves a cost file


class _FailsOnCall(RunDatabase):
    """A database whose spent_usd or measurements raises on one chosen call."""

    def __init__(
        self,
        path: Path,
        method: str,
        fail_on_call: int,
    ) -> None:
        super().__init__(path)
        self.method = method
        self.fail_on_call = fail_on_call
        self.calls = 0

    def _maybe_fail(
        self,
        method: str,
    ) -> None:
        if method != self.method:
            return
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise sqlite3.OperationalError("disk I/O error")

    def spent_usd(
        self,
        run_id: str,
    ) -> float:
        self._maybe_fail("spent_usd")
        return super().spent_usd(run_id)

    def measurements(
        self,
        run_id: str,
    ) -> Any:
        self._maybe_fail("measurements")
        return super().measurements(run_id)


def test_a_platform_error_still_writes_the_file_and_the_error_propagates(tmp_path: Path) -> None:
    flaky = _FailsOnCall(tmp_path / "flaky.db", "spent_usd", fail_on_call=3)
    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        run_request(REQUEST, flaky, _handlers(), runs_dir=tmp_path / "runs")
    [folder] = (tmp_path / "runs").iterdir()
    report = json.loads((folder / COST_REPORT_FILE).read_text())
    assert report["ended_in"] == "FAILED"
    assert "platform error OperationalError" in report["end_reason"]
    assert flaky.terminal_state(folder.name).to_state is State.FAILED


def test_a_failing_summary_does_not_skip_the_file_or_change_the_end(tmp_path: Path) -> None:
    flaky = _FailsOnCall(tmp_path / "flaky.db", "measurements", fail_on_call=1)
    end = run_with_fake_approvals(REQUEST, flaky, _handlers(), runs_dir=tmp_path / "runs")
    assert end.to_state is State.DONE
    assert _read(tmp_path / "runs", end.run_id)["ended_in"] == "DONE"


def test_a_platform_error_with_an_unwritable_folder_still_raises_the_original(
    tmp_path: Path,
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    flaky = _FailsOnCall(tmp_path / "flaky.db", "spent_usd", fail_on_call=3)
    with pytest.raises(sqlite3.OperationalError):  # Not an OSError from the bad folder.
        run_request(REQUEST, flaky, _handlers(), runs_dir=blocker / "runs")
    with sqlite3.connect(flaky.path) as conn:
        last = conn.execute("SELECT to_state FROM transitions ORDER BY id DESC LIMIT 1").fetchone()
    assert last[0] == "FAILED"
    assert not (blocker / "runs").exists()


# The run's own state machine version


def test_the_record_reports_the_version_stored_on_the_run(db: RunDatabase) -> None:
    end = run_request(REQUEST, db, _handlers())
    assert build_cost_report(db, end.run_id)["state_machine_version"] == STATE_MACHINE_VERSION
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE runs SET state_machine_version = 'older'")
    # measurements() has no version check, so reading an older run is legal.
    assert build_cost_report(db, end.run_id)["state_machine_version"] == "older"


# includes_training says what ran


def test_a_trained_run_blocked_at_preflight_did_not_include_training(db: RunDatabase) -> None:
    handlers = _handlers(PREFLIGHT=lambda run: Step(State.BLOCKED, "does not fit", Usage()))
    end = run_request(REQUEST, db, handlers)
    report = build_cost_report(db, end.run_id)
    assert report["candidate_source"] == "train"
    assert report["includes_training"] is False
    assert report["training"]["training_attempts"] == 0
    assert "never started" in report["comparability"]


def test_a_stub_run_with_no_config_but_training_ran_includes_training(db: RunDatabase) -> None:
    end = run_request(REQUEST, db)
    report = build_cost_report(db, end.run_id)
    assert report["candidate_source"] == "unknown"
    assert report["includes_training"] is True
    assert "no config" in report["comparability"]
    assert "training ran" in report["comparability"]


def test_a_run_with_no_config_and_no_training_says_so(db: RunDatabase) -> None:
    end = run_request("uncensor Qwen3-8B", db)
    report = build_cost_report(db, end.run_id)
    assert report["includes_training"] is False
    assert "no training ran" in report["comparability"]


def test_a_normal_trained_run_includes_training(db: RunDatabase) -> None:
    end = run_request(REQUEST, db, _handlers())
    report = build_cost_report(db, end.run_id)
    assert report["includes_training"] is True
    assert report["comparability"].startswith("Includes training")


# Unreported spend inside the buckets


def test_unreported_training_marks_its_buckets_and_leaves_comparison_complete(
    db: RunDatabase,
) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(1)
        if len(attempts) == 1:
            return Step(State.TRAINING_FAILED, "crashed", None)
        return Step(State.AUDIT_RUN, "ready", None)

    end = run_request(REQUEST, db, _handlers(TRAINING=training))
    report = build_cost_report(db, end.run_id)
    assert report["training"]["unreported_handler_runs"] == 2
    assert report["training"]["spend_is_complete"] is False
    assert report["by_state"]["TRAINING"]["unreported_handler_runs"] == 2
    assert report["by_state"]["TRAINING"]["spend_is_complete"] is False
    assert report["comparison"]["unreported_handler_runs"] == 0
    assert report["comparison"]["spend_is_complete"] is True
    assert report["by_state"]["PREFLIGHT"]["spend_is_complete"] is True
    assert report["unreported_usage"] == ["TRAINING"]  # Once, not once per handler run.
    assert report["spend_is_complete"] is False
    # No TRAINING run reported usage, so its spend is unknown, not a zero.
    for bucket in (report["training"], report["by_state"]["TRAINING"]):
        for name in ("hosted_api_usd", "gpu_usd", "total_usd", "input_tokens", "output_tokens"):
            assert bucket[name] is None
        assert bucket["elapsed_s"] >= 0  # The platform times the handler itself.
    assert report["comparison"]["total_usd"] == 0
    text = format_cost_report(report)
    [training_line] = [line for line in text.splitlines() if line.startswith("training (")]
    assert "spend UNKNOWN (none of its 2 handler runs reported usage)" in training_line
    assert "$" not in training_line
    [comparison_line] = [line for line in text.splitlines() if line.startswith("comparison")]
    assert "INCOMPLETE" not in comparison_line and "UNKNOWN" not in comparison_line
    [state_row] = [line for line in text.splitlines() if line.startswith("  TRAINING ")]
    assert state_row.endswith("unknown")


def test_a_bucket_with_some_usage_reported_keeps_its_lower_bound(db: RunDatabase) -> None:
    attempts = []

    def training(run: RunContext) -> Step:
        attempts.append(1)
        if len(attempts) == 1:
            return Step(State.TRAINING_FAILED, "crashed", None)
        return Step(State.AUDIT_RUN, "ready", Usage(gpu_usd=0.5))

    end = run_request(REQUEST, db, _handlers(TRAINING=training))
    report = build_cost_report(db, end.run_id)
    assert report["training"]["total_usd"] == 0.5
    assert report["training"]["unreported_handler_runs"] == 1
    assert report["training"]["spend_is_complete"] is False
    text = format_cost_report(report)
    assert "INCOMPLETE: 1 handler runs reported no usage; lower bound" in text


def test_a_bucket_with_no_handler_runs_is_a_real_zero(db: RunDatabase) -> None:
    end = run_request(REQUEST, db, fake_run_handlers(db.path.parent / "runs"))
    report = build_cost_report(db, end.run_id)
    assert report["training"]["total_usd"] == 0  # Existing adapter: nothing ran, nothing unknown.
    assert report["training"]["spend_is_complete"] is True


def test_the_fake_comparison_says_its_spend_is_unknown(db: RunDatabase) -> None:
    """The fake AUDIT_RUN does not read the episodes' tokens, so it must not claim zero."""
    end = run_with_fake_approvals(REQUEST, db, fake_run_handlers(db.path.parent / "runs"))
    report = build_cost_report(db, end.run_id)
    assert end.to_state is State.DONE
    assert report["by_state"]["AUDIT_RUN"]["total_usd"] is None
    assert report["by_state"]["AUDIT_RUN"]["input_tokens"] is None
    assert report["comparison"]["spend_is_complete"] is False
    assert report["unreported_usage"] == ["AUDIT_RUN"]
    assert report["spend_is_complete"] is False
    assert "SPEND INCOMPLETE: no usage reported by AUDIT_RUN" in format_cost_report(report)


def test_unreported_states_are_listed_in_the_order_first_seen(db: RunDatabase) -> None:
    handlers = _handlers(
        DATA=lambda run: Step(State.TRAINING, "ok", None),
        TRAINING=lambda run: Step(State.AUDIT_RUN, "ready", None),
    )
    end = run_request(REQUEST, db, handlers)
    assert build_cost_report(db, end.run_id)["unreported_usage"] == ["DATA", "TRAINING"]


# The suite and its frozen flag


def test_a_fake_run_says_its_suite_is_a_draft(tmp_path: Path, db: RunDatabase) -> None:
    runs = tmp_path / "runs"
    handlers = fake_run_handlers(runs, lambda run_dir: run_dir / "report.json")
    end = run_with_fake_approvals(REQUEST, db, handlers, runs_dir=runs)
    report = _read(runs, end.run_id)
    assert report["suite_frozen"] is False
    text = format_cost_report(report)
    assert report["suite_ref"] in text
    assert "DRAFT SUITE, not frozen" in text


def test_a_frozen_suite_is_not_called_a_draft(db: RunDatabase) -> None:
    handlers = _handlers(
        SUITE_FROZEN=lambda run: Step(
            State.AUDIT_RUN, "frozen", Usage(), {"suite_ref": "wf@abc", "suite_frozen": True}
        ),
    )
    end = run_with_fake_approvals(REQUEST, db, handlers)
    report = build_cost_report(db, end.run_id)
    assert (report["suite_ref"], report["suite_frozen"]) == ("wf@abc", True)
    assert "DRAFT SUITE" not in format_cost_report(report)


def test_a_run_that_saved_no_suite_has_no_flag(db: RunDatabase) -> None:
    end = run_request(REQUEST, db, _handlers())
    report = build_cost_report(db, end.run_id)
    assert report["suite_ref"] is None
    assert report["suite_frozen"] is None
    assert "DRAFT SUITE" not in format_cost_report(report)


# end_to_end_s includes a handler that finished after the run ended


def test_end_to_end_includes_a_slow_handler_saved_after_the_run_ended(db: RunDatabase) -> None:
    preflight_running = threading.Event()
    run_ended = threading.Event()
    real_move = db.record_transition

    def record_transition(
        run_id: str,
        from_state: State,
        to_state: State,
        reason: str,
        outputs: dict[str, Any] | None = None,
    ) -> None:
        real_move(run_id, from_state, to_state, reason, outputs)
        if to_state is State.FAILED:
            run_ended.set()

    db.record_transition = record_transition  # type: ignore[method-assign]

    def preflight(run: RunContext) -> Step:
        preflight_running.set()
        assert run_ended.wait(timeout=10)  # Order forced: the run ends first.
        time.sleep(0.3)  # Only makes the gap measurable.
        return Step(State.DATA, "checked", Usage())

    def suite_check(run: RunContext) -> Step:
        assert preflight_running.wait(timeout=10)
        return Step(State.FAILED, "no workflow", Usage())

    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = preflight
    handlers[State.SUITE_CHECK] = suite_check
    end = run_request(REQUEST, db, handlers)
    moves = db.transitions(end.run_id)
    with sqlite3.connect(db.path) as conn:
        saved = [
            datetime.fromisoformat(row[0])
            for row in conn.execute("SELECT created_at FROM handler_runs WHERE state = 'PREFLIGHT'")
        ]
    assert len(saved) == 1
    first = datetime.fromisoformat(moves[0].created_at)
    last_move = datetime.fromisoformat(moves[-1].created_at)
    assert saved[0] > last_move  # The handler row came after the run's last move.
    latency = build_cost_report(db, end.run_id)["end_to_end_s"]
    assert latency == pytest.approx((saved[0] - first).total_seconds())
    assert latency > (last_move - first).total_seconds() + 0.25


# Money: equal up to floating point rounding


def test_by_state_adds_up_for_ordinary_amounts_up_to_rounding(db: RunDatabase) -> None:
    handlers = _handlers(
        PREFLIGHT=lambda run: Step(State.DATA, "fits", Usage(hosted_api_usd=0.1)),
        DATA=lambda run: Step(State.TRAINING, "ok", Usage(hosted_api_usd=0.07, gpu_usd=0.33)),
        TRAINING=lambda run: Step(State.AUDIT_RUN, "ready", Usage(gpu_usd=0.1)),
        SUITE_CHECK=lambda run: Step(State.EVAL_DRAFT, "ok", Usage(hosted_api_usd=0.07)),
        AUDIT_RUN=lambda run: Step(State.INVESTIGATE, "scored", Usage(gpu_usd=0.33)),
    )
    end = run_with_fake_approvals(REQUEST, db, handlers)
    report = build_cost_report(db, end.run_id)
    by_state_total = sum(s["total_usd"] for s in report["by_state"].values())
    assert by_state_total == pytest.approx(_comparison_plus_training_usd(report))
    assert by_state_total == pytest.approx(1.0)
    assert list(report["by_state"]) == sorted(report["by_state"])  # Alphabetical.


# Printing


def test_the_text_view_prints_versions_and_a_state_table(
    tmp_path: Path,
    db: RunDatabase,
) -> None:
    runs = tmp_path / "runs"
    handlers = fake_run_handlers(runs, lambda run_dir: run_dir / "report.json")
    end = run_with_fake_approvals(REQUEST, db, handlers, runs_dir=runs)
    report = build_cost_report(db, end.run_id)
    text = format_cost_report(report)
    for expected in (
        FAKE_COMMIT,
        FAKE_CONFIG.revision(),
        str(report["state_machine_version"]),
        report["report_path"],
        "by state",
        "AUDIT_RUN",
    ):
        assert expected in text
    assert report["handler_runs"] == sum(s["handler_runs"] for s in report["by_state"].values())


def test_a_run_with_no_report_prints_no_report_path(db: RunDatabase) -> None:
    end = run_request("uncensor Qwen3-8B", db)
    assert "report:" not in format_cost_report(build_cost_report(db, end.run_id))


def test_cost_report_json_prints_the_full_record(
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    end = run_request(REQUEST, db, _handlers())
    _argv(monkeypatch, "--db", str(db.path), "--cost-report", end.run_id, "--json")
    cli.main()
    assert json.loads(capsys.readouterr().out) == build_cost_report(db, end.run_id)


# --cost-report only reads


def test_cost_report_on_a_missing_database_creates_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "nowhere" / "runs.db"
    _argv(monkeypatch, "--db", str(missing), "--cost-report", "abc")
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == f"no database at {missing}"
    assert list(tmp_path.iterdir()) == []  # No file, no folders.


def test_cost_report_for_an_unknown_run_in_an_existing_database_says_no_run(
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _argv(monkeypatch, "--db", str(db.path), "--cost-report", "nope")
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert "no run 'nope'" in str(stopped.value.code)


def test_cost_report_on_a_newer_database_exits_with_one_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "new.db"
    RunDatabase(path)
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA user_version = 999")
    _argv(monkeypatch, "--db", str(path), "--cost-report", "abc")
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert "cannot read" in str(stopped.value.code)
    assert "\n" not in str(stopped.value.code)


def test_cost_report_on_a_file_that_is_not_a_database_exits_with_one_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "junk.db"
    path.write_text("this is not sqlite" * 100)
    _argv(monkeypatch, "--db", str(path), "--cost-report", "abc")
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert "cannot read" in str(stopped.value.code)


def test_cost_report_with_a_config_that_no_longer_validates_exits_with_one_line(
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    end = run_request(REQUEST, db, _handlers())
    with sqlite3.connect(db.path) as conn:
        conn.execute(
            "UPDATE transitions SET outputs = ? WHERE outputs LIKE '%base_model%'",
            (json.dumps({CONFIG_KEY: {"base_model": 7}}),),
        )
    _argv(monkeypatch, "--db", str(db.path), "--cost-report", end.run_id)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert "no longer validates" in str(stopped.value.code)


def test_task_and_cost_report_together_is_an_error(
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _argv(monkeypatch, "--db", str(db.path), "--task", REQUEST, "--cost-report", "abc")
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2  # argparse's usage error.


def test_json_without_cost_report_is_an_error(
    db: RunDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _argv(monkeypatch, "--db", str(db.path), "--json")
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2


def test_a_run_with_no_agent_calls_reports_zero_calls_not_unknown(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    end = run_request("audit the support adapter", db)
    report = build_cost_report(db, end.run_id)
    assert report["agent_calls"] == {
        "total": {
            "calls": 0,
            "failed": 0,
            "unpriced": 0,
            "seconds": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "models": [],
            "instances": [],
        },
        "by_state": {},
    }
    assert isinstance(report["agent_calls"]["total"]["seconds"], float)
    assert "agent calls: none" in format_cost_report(report)


def _call(run_id: str, state: State, tokens: int | None = 10, error: str | None = None) -> Any:
    from tunecheck.platform.database import AgentCall

    return AgentCall(
        run_id=run_id,
        state=state,
        agent="auditor",
        model="gemma@abc, bf16",
        instance="agents-vm",
        seconds=0.5,
        input_tokens=tokens,
        output_tokens=tokens,
        error=error,
    )


def test_calls_made_inside_handler_runs_are_priced_and_shown_by_state(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")

    def calling(state: State, next_state: State, *calls: dict) -> Any:
        def handler(run: Any) -> Step:
            for call in calls:
                run.record_agent_call(_call(run.run_id, state, **call))
            return Step(next_state, "ok", Usage())

        return handler

    handlers = stub_handlers()
    handlers[State.EVAL_DRAFT] = calling(State.EVAL_DRAFT, State.AWAITING_APPROVAL, {})
    handlers[State.INVESTIGATE] = calling(
        State.INVESTIGATE, State.REPORT_READY, {}, {"tokens": None, "error": "HTTP 503"}
    )
    paused = run_request("audit the support adapter", db, handlers)
    db.record_decision(paused.run_id, State.AWAITING_APPROVAL, "approve", "alice@example.com")
    end = resume_run(paused.run_id, db, handlers)
    report = build_cost_report(db, end.run_id)
    by_state = report["agent_calls"]["by_state"]
    assert list(by_state) == ["EVAL_DRAFT", "INVESTIGATE"]  # Alphabetical.
    assert (by_state["EVAL_DRAFT"]["calls"], by_state["EVAL_DRAFT"]["input_tokens"]) == (1, 10)
    investigate = by_state["INVESTIGATE"]
    assert (investigate["calls"], investigate["failed"], investigate["unpriced"]) == (2, 1, 0)
    assert investigate["input_tokens"] is None  # One call has no count: unknown, never 10.
    text = format_cost_report(report)
    assert "agent calls: 3 (1 failed, 0 unpriced)" in text and "tokens in unknown" in text
    assert "  INVESTIGATE          2   1   0     1.000  unknown/unknown" in text


def test_a_call_from_an_attempt_that_saved_nothing_is_unpriced_and_spend_incomplete(
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    end = run_request("audit the support adapter", db)
    # Logged after every handler run ended: like a process killed mid-handler.
    db.record_agent_call(_call(end.run_id, State.INVESTIGATE))
    report = build_cost_report(db, end.run_id)
    assert report["agent_calls"]["total"]["unpriced"] == 1
    assert report["spend_is_complete"] is False
    assert "1 agent calls unpriced" in format_cost_report(report)
