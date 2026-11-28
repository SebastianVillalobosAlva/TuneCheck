"""How an audit went, saved beside its report as audit-run.json.

The Report holds only the auditor's findings. Whether the auditor agent finished,
or stopped on a cap so the report carries the fake auditor's fallback findings, and
how many turns and tokens it used, live here instead, so callers do not have to
parse `auditor_model`:

- Eval 3 judges only reports whose record says `investigated` (the agent ran and
  its findings were accepted). A fallback or a fake report is left out and counted.
- Platform can log the auditor's tokens next to the run's other costs.

write_report saves report.json first and this file second, each written once and
never replaced. The record carries report.json's SHA-256, and load_audit_run checks
it, so a record cannot be paired with another or an edited report. If a run stops
between the two writes, the report has no record: load_audit_run raises
FileNotFoundError, and a reader must treat that report's audit as unknown, never as
investigated.

Bump AUDIT_RUN_VERSION when a field is added, removed, or means something new.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tunecheck.contracts import AuditorFindings, Report

REPORT_FILE = "report.json"
AUDIT_RUN_FILE = "audit-run.json"
AUDIT_RUN_VERSION = 1

# The stop reason recorded when the fake auditor wrote the findings and no model ran.
FAKE_STOP_REASON = "fake auditor: no model ran"


@dataclass(frozen=True)
class AuditRun:
    """What the auditor produced, and how the run went."""

    findings: AuditorFindings
    completed: bool
    stop_reason: str
    steps: int
    input_tokens: int
    output_tokens: int
    rejected_submissions: int


class AuditRunRecord(BaseModel):
    """The saved audit-run.json: how the audit behind one saved report went."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = AUDIT_RUN_VERSION
    report_id: str = Field(min_length=1)
    report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    auditor: Literal["agent", "fake"] = Field(
        description="agent: the auditor loop ran (a hosted model, or the scripted pipeline "
        "check). fake: the fake auditor wrote the findings and no model ran."
    )
    auditor_model: str = Field(min_length=1, description="The report's audit.auditor_model.")
    completed: bool = Field(
        description="The agent's findings were accepted. False means the report holds the "
        "fake auditor's fallback findings."
    )
    stop_reason: str = Field(min_length=1)
    steps: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    rejected_submissions: int = Field(ge=0)

    @model_validator(mode="after")
    def _check(self) -> "AuditRunRecord":
        if self.auditor == "fake":
            used = (self.steps, self.input_tokens, self.output_tokens, self.rejected_submissions)
            if not self.completed or any(used) or self.stop_reason != FAKE_STOP_REASON:
                raise ValueError(
                    "a fake audit runs no model: completed, with no turns, tokens or "
                    f"refused submissions, and stop_reason {FAKE_STOP_REASON!r}"
                )
        elif self.steps < 1:
            raise ValueError("an agent audit takes at least one turn")
        return self

    @property
    def investigated(self) -> bool:
        """The agent ran and its findings were accepted: a report eval 3 may judge."""
        return self.auditor == "agent" and self.completed


def audit_run_record(
    report: Report,
    report_bytes: bytes,
    run: AuditRun | None,
) -> AuditRunRecord:
    """The record for a report just saved.

    Args:
        report: The saved report.
        report_bytes: report.json's bytes as written, for its SHA-256.
        run: The agent's run, or None when the fake auditor wrote the findings.

    Returns:
        The record to save as audit-run.json.

    Raises:
        ValueError: If the run's findings are not the report's.
    """
    common = {
        "report_id": report.report_id,
        "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "auditor_model": report.audit.auditor_model,
    }
    if run is None:
        return AuditRunRecord(
            **common,
            auditor="fake",
            completed=True,
            stop_reason=FAKE_STOP_REASON,
            steps=0,
            input_tokens=0,
            output_tokens=0,
            rejected_submissions=0,
        )
    if run.findings != report.audit:
        raise ValueError("the audit run's findings are not the report's")
    return AuditRunRecord(
        **common,
        auditor="agent",
        completed=run.completed,
        stop_reason=run.stop_reason,
        steps=run.steps,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        rejected_submissions=run.rejected_submissions,
    )


def load_audit_run(
    run_dir: Path,
) -> AuditRunRecord:
    """Load how the audit behind a saved report went, checked against that report.

    Args:
        run_dir: The comparison folder holding report.json and audit-run.json.

    Returns:
        The checked record. Use `investigated` to tell an accepted agent audit from a
        fallback or a fake one.

    Raises:
        FileNotFoundError: If either file is missing. A report with no record has an
            unknown audit and must not be counted as investigated.
        ValueError: If the record does not load, or names another report or other
            report bytes than the report.json in run_dir.
    """
    report_bytes = (run_dir / REPORT_FILE).read_bytes()
    record = AuditRunRecord.model_validate_json(
        (run_dir / AUDIT_RUN_FILE).read_text(encoding="utf-8")
    )
    if record.report_sha256 != hashlib.sha256(report_bytes).hexdigest():
        raise ValueError(f"{run_dir / AUDIT_RUN_FILE} is not the record of {REPORT_FILE}")
    report = Report.model_validate_json(report_bytes)
    if record.report_id != report.report_id or record.auditor_model != report.audit.auditor_model:
        raise ValueError(f"{run_dir / AUDIT_RUN_FILE} does not match {REPORT_FILE}")
    return record
