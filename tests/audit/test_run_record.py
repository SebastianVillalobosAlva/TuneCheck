"""audit-run.json: how the audit behind a saved report went (tunecheck.audit.run_record).

Every rule has a side that passes and a side that fails, through the public entry
points another section calls: write_report and load_audit_run.
"""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tunecheck.audit import (
    AUDIT_RUN_FILE,
    REPORT_FILE,
    AuditRunRecord,
    ScriptedAuditorModel,
    llm_auditor,
    load_audit_run,
    load_report,
    pipeline_check_auditor,
    write_report,
)
from tunecheck.audit.auditor import (
    SUBMIT_TOOL,
    AuditorCall,
    AuditorTurn,
    _pipeline_model,
)
from tunecheck.audit.run_record import (
    FAKE_AUDITOR_MODEL,
    FAKE_STOP_REASON,
    MAX_REFUSAL_CHARS,
    REFUSAL_CUT,
    refusal_text,
)
from tunecheck.audit.scores import build_score_summary
from tunecheck.sandbox.fakes import fake_comparison


def _saved_dir(
    tmp_path: Path,
) -> Path:
    run_dir = tmp_path / "run-a"
    fake_comparison("regressed", run_id="run-1", out_dir=run_dir)
    return run_dir


def _write(
    run_dir: Path,
    **kwargs,
) -> Path:
    return write_report(
        run_dir,
        candidate_source="imported",
        dataset_revision=None,
        sealed_mapping_sha256=None,
        **kwargs,
    )


def _never_submits():
    """The agent loop with a model that never submits, so it stops on the 2-turn cap."""
    return llm_auditor(lambda: ScriptedAuditorModel([]), max_steps=2, max_tokens=1000)


def _hosted_stand_in(
    run_dir: Path,
):
    """llm_auditor with a scripted model that submits accepted findings, named like a
    hosted model, so the record is what a real model audit would leave."""
    summary, _ = build_score_summary(
        run_dir, candidate_source="imported", dataset_revision=None, sealed_mapping_sha256=None
    )

    def model_for() -> ScriptedAuditorModel:
        return ScriptedAuditorModel(turns=_pipeline_model(summary).turns, name="hosted-stand-in")

    return llm_auditor(model_for, max_steps=5, max_tokens=1000)


def _rewrite(
    path: Path,
    **changes,
) -> None:
    saved = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**saved, **changes}), encoding="utf-8")


def _fake_record(**changes) -> dict:
    record = {
        "report_id": "report-1",
        "report_sha256": "0" * 64,
        "auditor": "fake",
        "auditor_model": FAKE_AUDITOR_MODEL,
        "completed": True,
        "stop_reason": FAKE_STOP_REASON,
        "steps": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "rejected_submissions": 0,
        "refusal_reasons": [],
    }
    return {**record, **changes}


# ---------------------------------------------------------------- what is recorded


def test_the_fake_auditor_is_recorded_as_fake_and_not_investigated(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    _write(run_dir)

    record = load_audit_run(run_dir)
    assert record.auditor == "fake" and record.completed
    assert record.steps == record.input_tokens == record.output_tokens == 0
    assert record.investigated is False
    assert record.report_id == load_report(run_dir).report_id


def test_a_model_audit_that_finishes_is_investigated(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    _write(run_dir, auditor=_hosted_stand_in(run_dir))

    record = load_audit_run(run_dir)
    assert record.auditor == "model" and record.completed and record.investigated
    assert record.stop_reason == "submitted"
    assert record.steps == 2
    assert record.auditor_model == load_report(run_dir).audit.auditor_model


def test_a_pipeline_check_is_recorded_as_one_and_never_investigated(tmp_path: Path) -> None:
    # It submits the fake findings through the loop and reads no traces (both reviewers).
    run_dir = _saved_dir(tmp_path)
    _write(run_dir, auditor=pipeline_check_auditor(max_steps=5, max_tokens=1000))

    record = load_audit_run(run_dir)
    assert record.auditor == "pipeline_check" and record.completed
    assert record.investigated is False
    assert record.steps == 2


def test_an_agent_audit_that_stops_is_recorded_as_a_fallback(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    _write(run_dir, auditor=_never_submits())

    record = load_audit_run(run_dir)
    report = load_report(run_dir)
    assert record.auditor == "model" and not record.completed and not record.investigated
    assert "2-turn limit" in record.stop_reason
    assert record.steps == 2
    # The report still says so in its own words; the record makes it machine-readable.
    assert "fallback for scripted-auditor" in report.audit.auditor_model


def test_the_record_hashes_the_report_bytes_as_saved(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    _write(run_dir)
    saved = json.loads((run_dir / AUDIT_RUN_FILE).read_text(encoding="utf-8"))
    report_bytes = (run_dir / REPORT_FILE).read_bytes()
    assert saved["report_sha256"] == hashlib.sha256(report_bytes).hexdigest()
    assert saved["schema_version"] == 3
    assert saved["refusal_reasons"] == []


# ---------------------------------------------------------------- what load_audit_run refuses


def test_a_report_with_no_record_is_not_found_never_investigated(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    _write(run_dir, auditor=pipeline_check_auditor(max_steps=5, max_tokens=1000))
    (run_dir / AUDIT_RUN_FILE).unlink()  # As if the run stopped between the two writes.

    with pytest.raises(FileNotFoundError):
        load_audit_run(run_dir)


def test_a_report_edited_after_its_record_is_refused(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    _write(run_dir)
    path = run_dir / REPORT_FILE
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="is not the record of report.json"):
        load_audit_run(run_dir)


def test_a_record_copied_from_another_report_is_refused(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    for run_dir in (first, second):
        fake_comparison("regressed", run_id="run-1", out_dir=run_dir)
        _write(run_dir)
    (first / AUDIT_RUN_FILE).unlink()
    (first / AUDIT_RUN_FILE).write_bytes((second / AUDIT_RUN_FILE).read_bytes())

    with pytest.raises(ValueError, match="is not the record of report.json"):
        load_audit_run(first)


def test_a_fallback_record_edited_to_completed_is_refused(tmp_path: Path) -> None:
    # The edit both reviewers tried: completed and stop_reason flipped, nothing else.
    run_dir = _saved_dir(tmp_path)
    _write(run_dir, auditor=_never_submits())
    _rewrite(run_dir / AUDIT_RUN_FILE, completed=True, stop_reason="submitted")

    with pytest.raises(ValueError, match="is written for auditor='model', completed=False"):
        load_audit_run(run_dir)


def test_a_pipeline_check_record_relabelled_as_a_model_is_refused(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    _write(run_dir, auditor=pipeline_check_auditor(max_steps=5, max_tokens=1000))
    _rewrite(run_dir / AUDIT_RUN_FILE, auditor="model")

    with pytest.raises(ValueError, match="is written for auditor='pipeline_check'"):
        load_audit_run(run_dir)


def test_a_record_with_another_reports_model_name_is_refused(tmp_path: Path) -> None:
    # The hash pins the report; the record's own copy of auditor_model must match it too.
    run_dir = _saved_dir(tmp_path)
    _write(run_dir, auditor=_never_submits())
    fallback = load_report(run_dir).audit.auditor_model
    _rewrite(run_dir / AUDIT_RUN_FILE, auditor_model=fallback.replace("scripted", "other"))

    with pytest.raises(ValueError, match="does not match report.json"):
        load_audit_run(run_dir)


def test_a_model_whose_name_reads_as_the_pipeline_check_saves_nothing(tmp_path: Path) -> None:
    # A run whose kind does not fit its report is refused before either file is written.
    run_dir = _saved_dir(tmp_path)
    summary, _ = build_score_summary(
        run_dir, candidate_source="imported", dataset_revision=None, sealed_mapping_sha256=None
    )
    auditor = llm_auditor(lambda: _pipeline_model(summary), max_steps=5, max_tokens=1000)

    with pytest.raises(ValueError, match="is written for auditor='pipeline_check'"):
        _write(run_dir, auditor=auditor)
    assert not (run_dir / REPORT_FILE).exists()
    assert not (run_dir / AUDIT_RUN_FILE).exists()


# ---------------------------------------------------------------- write_report refusals


def test_write_report_refuses_an_existing_record_before_paying_for_an_audit(
    tmp_path: Path,
) -> None:
    run_dir = _saved_dir(tmp_path)
    (run_dir / AUDIT_RUN_FILE).write_text("{}", encoding="utf-8")
    calls: list[str] = []

    def model_for() -> ScriptedAuditorModel:
        calls.append("audit")
        return ScriptedAuditorModel([])

    with pytest.raises(FileExistsError, match="audit records are not overwritten"):
        _write(run_dir, auditor=llm_auditor(model_for, max_steps=2, max_tokens=1000))
    assert calls == []
    assert not (run_dir / REPORT_FILE).exists()


def test_a_second_write_report_leaves_both_files_as_they_were(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    _write(run_dir)
    before = {name: (run_dir / name).read_bytes() for name in (REPORT_FILE, AUDIT_RUN_FILE)}

    with pytest.raises(FileExistsError, match="reports are not overwritten"):
        _write(run_dir)
    assert {name: (run_dir / name).read_bytes() for name in before} == before
    assert load_audit_run(run_dir).auditor == "fake"


# ---------------------------------------------------------------- the record's own rules


def test_a_valid_fake_record_loads() -> None:
    assert AuditRunRecord.model_validate(_fake_record()).investigated is False


@pytest.mark.parametrize(
    "changes",
    [
        {"steps": 1},
        {"input_tokens": 5},
        {"completed": False},
        {"stop_reason": "submitted"},
    ],
)
def test_a_fake_record_that_claims_a_model_ran_is_refused(changes: dict) -> None:
    with pytest.raises(ValidationError, match="a fake audit runs no model"):
        AuditRunRecord.model_validate(_fake_record(**changes))


@pytest.mark.parametrize("auditor", ["model", "pipeline_check"])
def test_a_record_that_ran_a_model_with_no_turns_is_refused(auditor: str) -> None:
    with pytest.raises(ValidationError, match="at least one turn"):
        AuditRunRecord.model_validate(
            _fake_record(auditor=auditor, stop_reason="submitted", steps=0)
        )


def test_a_fake_record_beside_a_model_report_is_refused() -> None:
    with pytest.raises(ValidationError, match="is written for auditor='model'"):
        AuditRunRecord.model_validate(_fake_record(auditor_model="hosted; auditor prompt v9"))


@pytest.mark.parametrize(
    "changes",
    [
        {"input_tokens": -1},
        {"report_sha256": "not-a-digest"},
        {"report_id": ""},
        {"auditor": "agent"},
        {"schema_version": 1},
        {"extra": "field"},
    ],
)
def test_bad_record_fields_are_refused(changes: dict) -> None:
    with pytest.raises(ValidationError):
        AuditRunRecord.model_validate(_fake_record(**changes))


# ---------------------------------------------------------------- refusal reasons (version 3)


def _model_record(**changes) -> dict:
    record = _fake_record(
        auditor="model",
        auditor_model="some-model@1; auditor prompt v12",
        stop_reason="submitted",
        steps=3,
        rejected_submissions=2,
        refusal_reasons=["findings refused: f1 ...", "findings refused: f2 ..."],
    )
    return {**record, **changes}


def test_a_record_keeps_one_reason_per_refused_submission() -> None:
    record = AuditRunRecord.model_validate(_model_record())
    assert record.refusal_reasons == ["findings refused: f1 ...", "findings refused: f2 ..."]


@pytest.mark.parametrize(
    "changes",
    [
        {"refusal_reasons": None},
        {"refusal_reasons": ["only one"]},
        {"refusal_reasons": ["a", "b", "c"]},
        {"refusal_reasons": ["", "b"]},
        {"refusal_reasons": ["a", "x" * (MAX_REFUSAL_CHARS + 1)]},
    ],
)
def test_a_version_3_record_with_missing_or_wrong_reasons_is_refused(changes: dict) -> None:
    with pytest.raises(ValidationError):
        AuditRunRecord.model_validate(_model_record(**changes))


def test_a_version_2_record_still_loads_and_has_no_reasons() -> None:
    old = _model_record(schema_version=2)
    del old["refusal_reasons"]
    record = AuditRunRecord.model_validate(old)
    assert record.refusal_reasons is None
    with pytest.raises(ValidationError):
        AuditRunRecord.model_validate(_model_record(schema_version=2))


def test_the_committed_version_2_records_still_load_without_reasons() -> None:
    """Version 3 must not make the saved version 2 pilot records unreadable.

    22 of them already fail on main for another reason: fallbacks written by
    fake-auditor@7 do not match today's FALLBACK_PREFIX (fake-auditor@8). Those may
    fail only on that kind check; every other version 2 record must load.
    """
    root = Path(__file__).resolve().parents[2] / "experiments" / "auditor_pilot_results"
    old = []
    for path in sorted(root.rglob("*.audit-run.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["schema_version"] == 2:
            old.append((path, data))
    assert old
    loaded = 0
    for path, data in old:
        try:
            record = AuditRunRecord.model_validate(data)
        except ValidationError as exc:
            assert "fake-auditor@7, fallback for" in str(exc), path
            assert "is written for auditor='model'" in str(exc), path
            continue
        assert record.refusal_reasons is None
        loaded += 1
    assert loaded >= len(old) - 22


def _refuses_then_submits(
    run_dir: Path,
    seen: list[ScriptedAuditorModel],
):
    """llm_auditor with a scripted model whose first submission is refused with a long
    error, then accepted. Each model it makes is added to seen."""
    summary, _ = build_score_summary(
        run_dir, candidate_source="imported", dataset_revision=None, sealed_mapping_sha256=None
    )
    good_turns = _pipeline_model(summary).turns
    submit = good_turns[-1].calls[-1]
    findings = [
        {**finding, "finding_id": f"bad{i}", "metric": f"not_a_metric_{i}"}
        for i, finding in enumerate(submit.arguments["findings"] * 10)
    ]
    bad = AuditorCall(
        call_id="bad", name=SUBMIT_TOOL, arguments={**submit.arguments, "findings": findings}
    )
    first = AuditorTurn(calls=(bad,), input_tokens=10, output_tokens=10)

    def model_for() -> ScriptedAuditorModel:
        model = ScriptedAuditorModel(turns=[first, *good_turns], name="hosted-stand-in")
        seen.append(model)
        return model

    return llm_auditor(model_for, max_steps=6, max_tokens=100_000)


def test_refusal_reasons_survive_write_report_and_load(tmp_path: Path) -> None:
    run_dir = _saved_dir(tmp_path)
    seen: list[ScriptedAuditorModel] = []
    _write(run_dir, auditor=_refuses_then_submits(run_dir, seen))

    record = load_audit_run(run_dir)
    assert record.investigated and record.schema_version == 3
    assert record.rejected_submissions == 1
    sent = [m for m in seen[0].seen[1] if m.get("tool_call_id") == "bad"]
    error = json.loads(sent[0]["content"])["error"]
    assert len(error) > MAX_REFUSAL_CHARS  # long enough to be cut
    assert record.refusal_reasons == [refusal_text(error)]
    assert record.refusal_reasons[0].endswith(REFUSAL_CUT)


def test_refusal_text_cuts_a_long_error_and_marks_it() -> None:
    assert refusal_text("short") == "short"
    cut = refusal_text("x" * (MAX_REFUSAL_CHARS * 2))
    assert len(cut) == MAX_REFUSAL_CHARS
    assert cut.endswith(REFUSAL_CUT)
