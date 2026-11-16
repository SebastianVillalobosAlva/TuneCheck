"""The cost and latency record saved for every run that ends.

Tests go through run_request, run and the CLI main(), the entry points other
code uses. Each rule gets a case where the record is right and one where a
careless version would lie: unknown spend shown as zero, training spend counted
as comparison, a failed run with no file, or a bad folder changing the outcome.
"""

import json
import logging
import math
from pathlib import Path
from typing import Any

import pytest

from tunecheck import main as cli
from tunecheck.contracts import CandidateConfig, RunConfig
from tunecheck.platform.cost_report import (
    COST_REPORT_FILE,
    COST_REPORT_VERSION,
    build_cost_report,
    format_cost_report,
    write_cost_report,
)
from tunecheck.platform.database import RunDatabase, RunNotFoundError, Usage
from tunecheck.platform.graph import run_request
from tunecheck.platform.handlers import CONFIG_KEY, RunContext, Step, stub_handlers
from tunecheck.platform.integration import FAKE_COMMIT, FAKE_CONFIG, fake_run_handlers
from tunecheck.platform.orchestrator import OUT_OF_MEMORY, training_failed_handler
from tunecheck.platform.states import State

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
    end = run_request(REQUEST, db, handlers, runs_dir=runs)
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
    end = run_request(REQUEST, db, handlers)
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
    assert (
        sum(s["handler_runs"] for s in states) == report["failed_cases_and_retries"]["handler_runs"]
    )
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
    end = run_request(REQUEST, db, handlers, runs_dir=tmp_path)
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
        end = run_request(REQUEST, db, _handlers(), runs_dir=blocker / "runs")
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
    cli.run(REQUEST, db_path=tmp_path / "b.db")
    assert len(list((tmp_path / "with").glob(f"*/{COST_REPORT_FILE}"))) == 1
    assert not (tmp_path / "without").exists()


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
