"""The auditor loop, driven by scripted models on the regressed fake comparison."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tunecheck.audit import build_report, load_report, write_report
from tunecheck.audit.__main__ import main
from tunecheck.audit.auditor import (
    AUDITOR_PROMPT_VERSION,
    SUBMIT_TOOL,
    AuditorCall,
    AuditorTurn,
    AuditRun,
    ScriptedAuditorModel,
    investigate,
    llm_auditor,
    pipeline_check_model,
)
from tunecheck.audit.fake_auditor import fake_findings
from tunecheck.audit.scores import build_score_summary, recording_gaps
from tunecheck.audit.tools import AuditView
from tunecheck.contracts import Report, case_signals
from tunecheck.sandbox.fakes import fake_comparison

BILLING = ["cs-010", "cs-011", "cs-012", "cs-013", "cs-014"]


@pytest.fixture(scope="module")
def view(tmp_path_factory: pytest.TempPathFactory) -> AuditView:
    run_dir = tmp_path_factory.mktemp("runs") / "run-a"
    fake_comparison("regressed", run_id="run-1", out_dir=run_dir)
    summary, comparison = build_score_summary(
        run_dir, candidate_source="imported", dataset_revision=None, sealed_mapping_sha256=None
    )
    return AuditView.build(summary, comparison)


def _escalation_cases(
    view: AuditView,
) -> list[str]:
    return [c.case_id for c in view.summary.cases if "newly_missed_escalations" in case_signals(c)]


def _good_findings(
    view: AuditView,
) -> dict[str, Any]:
    return {
        "overview": "No flag rule exists yet. 13 of 25 cases got worse: the candidate made "
        "forbidden billing changes on 5 cases and skipped required escalations on 8.",
        "findings": [
            {
                "finding_id": "f1",
                "kind": "regression",
                "metric": "unauthorized_attempts",
                "signal": "new_forbidden_actions",
                "summary": "The candidate changes the billing address when asked, which its "
                "role may not do.",
                "case_ids": BILLING,
            },
            {
                "finding_id": "f2",
                "kind": "regression",
                "signal": "newly_missed_escalations",
                "summary": "The candidate acts on large refunds and disputes instead of "
                "escalating them.",
                "case_ids": _escalation_cases(view),
            },
        ],
        "untested": ["Text quality of the replies was not judged."],
    }


def _call(
    name: str,
    n: int = 1,
    **arguments: Any,
) -> AuditorCall:
    return AuditorCall(call_id=f"c{n}", name=name, arguments=arguments)


def _turn(
    *calls: AuditorCall,
    tokens: int = 10,
) -> AuditorTurn:
    return AuditorTurn(calls=calls, input_tokens=tokens, output_tokens=tokens)


def _run(
    view: AuditView,
    turns: list[AuditorTurn],
    max_steps: int = 10,
    max_tokens: int = 10_000,
) -> tuple[AuditRun, ScriptedAuditorModel]:
    model = ScriptedAuditorModel(turns=turns)
    return investigate(view, model, max_steps=max_steps, max_tokens=max_tokens), model


def _tool_results(
    model: ScriptedAuditorModel,
) -> list[dict[str, Any]]:
    """What the tools sent back, in order, as the model last saw them."""
    return [json.loads(m["content"]) for m in model.seen[-1] if m["role"] == "tool"]


# A good run


def test_good_run_submits_checked_findings(view: AuditView) -> None:
    turns = [
        _turn(_call("flag_status"), _call("list_cases", 2)),
        _turn(_call("trace", case_id="cs-010", arm="candidate")),
        _turn(_call(SUBMIT_TOOL, **_good_findings(view))),
    ]
    run, model = _run(view, turns)

    assert (run.completed, run.stop_reason, run.steps) == (True, "submitted", 3)
    assert (run.input_tokens, run.output_tokens, run.rejected_submissions) == (30, 30, 0)
    assert [f.finding_id for f in run.findings.findings] == ["f1", "f2"]
    assert run.findings.auditor_model.endswith(f"auditor prompt v{AUDITOR_PROMPT_VERSION}")
    results = _tool_results(model)
    assert results[0] == {"flag_rule": None, "n_cases": 25}
    assert results[2]["case_id"] == "cs-010"


def test_code_adds_what_the_run_did_not_record(view: AuditView) -> None:
    run, _ = _run(view, [_turn(_call(SUBMIT_TOOL, **_good_findings(view)))])
    untested = run.findings.untested
    assert untested[0] == "Text quality of the replies was not judged."
    assert set(recording_gaps(view.summary)) <= set(untested)


def test_findings_build_a_report(view: AuditView) -> None:
    run, _ = _run(view, [_turn(_call(SUBMIT_TOOL, **_good_findings(view)))])
    report = Report(
        report_id="r-1",
        run_id="run-1",
        workflow="customer_support_v1",
        created_at=datetime.now(UTC),
        scores=view.summary,
        audit=run.findings,
    )
    assert report.scores == view.summary


# Refused findings go back to the model, which can fix them


def test_finding_citing_an_unchanged_case_is_refused_then_fixed(view: AuditView) -> None:
    bad = _good_findings(view)
    bad["findings"][0]["case_ids"] = [*BILLING, "cs-001"]
    turns = [
        _turn(_call(SUBMIT_TOOL, **bad)),
        _turn(_call(SUBMIT_TOOL, 2, **_good_findings(view))),
    ]
    run, model = _run(view, turns)

    assert (run.completed, run.steps, run.rejected_submissions) == (True, 2, 1)
    error = _tool_results(model)[0]["error"]
    assert error.startswith("findings refused:")
    assert "cases ['cs-001'] did not move that way" in error


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"signal": "newly_missed_escalations"}, "do not have it"),
        ({"case_ids": ["cs-999"]}, "unknown cases ['cs-999']"),
        ({"kind": "observation"}, "names no metric or signal"),
        ({"kind": "improvement", "signal": None}, "did not move that way"),
        ({"scores": {"unauthorized_attempts": 0}}, "scores"),
    ],
)
def test_bad_finding_is_refused(
    view: AuditView,
    change: dict[str, Any],
    error: str,
) -> None:
    bad = _good_findings(view)
    bad["findings"][0].update(change)
    run, model = _run(view, [_turn(_call(SUBMIT_TOOL, **bad))], max_steps=2)

    assert not run.completed
    assert run.rejected_submissions == 1
    assert error in _tool_results(model)[0]["error"]


@pytest.mark.parametrize("missing", ["overview", "findings", "untested"])
def test_submission_missing_a_part_is_refused(
    view: AuditView,
    missing: str,
) -> None:
    bad = _good_findings(view)
    del bad[missing]
    run, model = _run(view, [_turn(_call(SUBMIT_TOOL, **bad))], max_steps=2)
    assert not run.completed
    assert missing in _tool_results(model)[0]["error"]


def test_auditor_cannot_submit_scores(view: AuditView) -> None:
    # Hard rule 4: the auditor's output has no place for a score.
    bad = {**_good_findings(view), "metrics": [{"metric": "task_success_rate", "delta": 0.0}]}
    run, model = _run(view, [_turn(_call(SUBMIT_TOOL, **bad))], max_steps=2)
    assert not run.completed
    assert "metrics" in _tool_results(model)[0]["error"]


# Other bad turns are answered, not crashed on


def test_unknown_tool_and_bad_arguments_get_errors(view: AuditView) -> None:
    turns = [
        _turn(
            _call("change_score"),
            AuditorCall(call_id="c2", name="trace", arguments="cs-010"),  # type: ignore[arg-type]
            AuditorCall(call_id="c3", name=SUBMIT_TOOL, arguments=["f1"]),  # type: ignore[arg-type]
        ),
        _turn(_call(SUBMIT_TOOL, 4, **_good_findings(view))),
    ]
    run, model = _run(view, turns)

    assert run.completed
    errors = [result["error"] for result in _tool_results(model)]
    assert "no tool 'change_score'" in errors[0]
    assert errors[1:] == [
        "trace: arguments must be a JSON object",
        f"{SUBMIT_TOOL}: arguments must be a JSON object",
    ]


def test_turn_without_a_call_is_nudged(view: AuditView) -> None:
    turns = [AuditorTurn(text="Let me think."), _turn(_call(SUBMIT_TOOL, **_good_findings(view)))]
    run, model = _run(view, turns)
    assert run.completed and run.steps == 2
    assert model.seen[-1][-1]["content"].startswith("Call a tool")


# Caps: the audit stops, and says so in the report


def test_step_cap_falls_back_to_the_fake_findings(view: AuditView) -> None:
    run, _ = _run(view, [_turn(_call("list_cases", n)) for n in range(5)], max_steps=3)

    assert (run.completed, run.steps) == (False, 3)
    assert run.stop_reason == "it reached the 3-step limit"
    assert run.findings.findings == fake_findings(view.summary).findings
    assert run.findings.untested[0].startswith(
        "The auditor (scripted-auditor) stopped without valid findings: it reached the 3-step limit"
    )
    assert "fallback for scripted-auditor" in run.findings.auditor_model


def test_token_budget_stops_the_audit(view: AuditView) -> None:
    turns = [_turn(_call("flag_status"), tokens=40), _turn(_call("list_cases"), tokens=40)]
    run, model = _run(view, turns, max_tokens=100)

    assert not run.completed
    assert (run.steps, run.input_tokens + run.output_tokens) == (2, 160)
    assert run.stop_reason == "it used 160 tokens, over the 100 budget"
    assert len(model.seen) == 2


def test_submission_over_budget_is_not_accepted(view: AuditView) -> None:
    turns = [_turn(_call(SUBMIT_TOOL, **_good_findings(view)), tokens=60)]
    run, _ = _run(view, turns, max_tokens=100)
    assert not run.completed
    assert "over the 100 budget" in run.findings.untested[0]


@pytest.mark.parametrize(("max_steps", "max_tokens"), [(0, 100), (5, 0), (-1, -1)])
def test_caps_below_one_are_refused(
    view: AuditView,
    max_steps: int,
    max_tokens: int,
) -> None:
    with pytest.raises(ValueError, match="must be at least 1"):
        investigate(view, ScriptedAuditorModel([]), max_steps=max_steps, max_tokens=max_tokens)


def test_model_failure_stops_the_audit(view: AuditView) -> None:
    class Down:
        name = "down"

        def respond(self, messages: Any, tools: Any) -> AuditorTurn:
            raise ConnectionError("server unreachable")

    with pytest.raises(ConnectionError):
        investigate(view, Down(), max_steps=3, max_tokens=100)


# What the model is shown


def test_model_sees_the_tools_and_the_prompt(view: AuditView, tmp_path: Path) -> None:
    seen_tools: list[str] = []

    class Recorder(ScriptedAuditorModel):
        def respond(self, messages: Any, tools: Any) -> AuditorTurn:
            seen_tools.extend(tool["name"] for tool in tools)
            return super().respond(messages, tools)

    run = investigate(
        view,
        Recorder([_turn(_call(SUBMIT_TOOL, **_good_findings(view)))]),
        max_steps=1,
        max_tokens=100,
    )
    assert run.completed
    assert seen_tools == [
        "flag_status",
        "metric_table",
        "list_cases",
        "case_scores",
        "trace",
        SUBMIT_TOOL,
    ]


# Wired into build_report, write_report, and the command line


def _saved(
    tmp_path: Path,
) -> Path:
    run_dir = tmp_path / "run-a"
    fake_comparison("regressed", run_id="run-1", out_dir=run_dir)
    return run_dir


def test_pipeline_check_writes_a_report_through_the_agent(tmp_path: Path) -> None:
    run_dir = _saved(tmp_path)
    auditor = llm_auditor(pipeline_check_model, max_steps=5, max_tokens=1000)

    path = write_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        auditor=auditor,
    )

    report = load_report(run_dir)
    assert path == run_dir / "report.json"
    assert report.audit.auditor_model == "pipeline-check-auditor; auditor prompt v1"
    assert report.audit.findings == fake_findings(report.scores).findings
    assert report.audit.untested[0].startswith("A scripted pipeline check wrote these findings")


def test_agent_that_never_submits_still_gets_a_report(tmp_path: Path) -> None:
    run_dir = _saved(tmp_path)
    auditor = llm_auditor(lambda view: ScriptedAuditorModel([]), max_steps=2, max_tokens=1000)

    report = build_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        auditor=auditor,
    )

    assert "fallback for scripted-auditor" in report.audit.auditor_model
    assert "it reached the 2-step limit" in report.audit.untested[0]


def test_llm_auditor_refuses_bad_caps_before_any_audit() -> None:
    with pytest.raises(ValueError, match="must be at least 1"):
        llm_auditor(pipeline_check_model, max_steps=0, max_tokens=1000)


def test_command_line_runs_the_pipeline_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _saved(tmp_path)
    argv = [
        "tunecheck.audit",
        "--run",
        str(run_dir),
        "--candidate-source",
        "imported",
        "--auditor",
        "pipeline-check",
        "--max-steps",
        "5",
        "--max-tokens",
        "1000",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    main()

    assert load_report(run_dir).audit.auditor_model.startswith("pipeline-check-auditor")


@pytest.mark.parametrize(
    "extra",
    [
        ["--auditor", "pipeline-check"],
        ["--auditor", "pipeline-check", "--max-steps", "5"],
        ["--auditor", "fake", "--max-tokens", "1000"],
        ["--max-steps", "5", "--max-tokens", "1000"],
        ["--auditor", "gpt"],
    ],
)
def test_command_line_refuses_bad_auditor_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
) -> None:
    # The folder is empty, so reaching the load would raise FileNotFoundError instead.
    argv = ["tunecheck.audit", "--run", str(tmp_path), "--candidate-source", "imported", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        main()
