"""How an audit went, saved beside its report as audit-run.json.

The Report holds only the auditor's findings. Which auditor wrote them (a hosted
model, the scripted pipeline check, or the fake), whether a model's findings were
accepted or it stopped on a cap so the report carries the fake auditor's fallback
findings, and how many turns and tokens it used, live here instead, so callers do
not have to parse `auditor_model`:

- Eval 3 judges only reports whose record says `investigated` (a hosted model ran
  and its findings were accepted). A fallback, a pipeline check, or a fake report is
  left out and counted.
- Platform can log the auditor's tokens next to the run's other costs.
- Each refused submission's error is kept, in order, so a fallback can be explained
  from the record alone, not only from the log.

Every FindingsBuilder returns an AuditRun that names its auditor, and write_report
copies it into this record. The record must agree with the report it describes: the
kind and outcome it claims are checked against the report's `auditor_model`, which
code writes in a fixed form for each kind (see _expected_kind). That check runs
before the report is saved and again on every load.

write_report saves report.json first and this file second, each written once and
never replaced. The record carries report.json's SHA-256, and load_audit_run checks
it, so a record cannot be paired with another or an edited report. If a run stops
between the two writes, the report has no record: load_audit_run raises
FileNotFoundError, and a reader must treat that report's audit as unknown, never as
investigated. build_report and save_report write no record either; write_report is
the only path that does.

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
# 2: auditor is "model", "pipeline_check" or "fake" (1 had "agent" for both of the
# first two), and the kind and outcome are checked against the report's auditor_model.
# 3: refusal_reasons keeps each refused submission's error, one per refusal, in order.
# Version 2 records (saved before, such as experiments/auditor_pilot_results/) still load.
AUDIT_RUN_VERSION = 3
# The longest refusal kept; a longer one is cut and ends in REFUSAL_CUT.
MAX_REFUSAL_CHARS = 1000
REFUSAL_CUT = " [cut]"
# How a refusal starts when its error was not sent: the turn's tool results were full,
# so the model was told only to make the call again later.
NOT_SENT_PREFIX = "not sent, the turn's tool results were full: "

# The fake auditor's auditor_model. Bump it when the findings the fake writes change
# (see tunecheck.audit.fake_auditor).
# 7: restate_flag names every flag signal, new_protected_field_changes included.
# 8: with a well-prompted base arm, untested says its prompt restates the scored rules.
FAKE_AUDITOR_MODEL = "fake-auditor@8"
# The scripted model's name in pipeline_check_auditor (tunecheck.audit.auditor).
PIPELINE_CHECK_MODEL = "pipeline-check-auditor"
# How a fallback report's auditor_model starts, when a model stopped before its
# findings were accepted.
FALLBACK_PREFIX = f"{FAKE_AUDITOR_MODEL}, fallback for "
# The stop reason recorded when the fake auditor wrote the findings and no model ran.
FAKE_STOP_REASON = "fake auditor: no model ran"

AuditorKind = Literal["model", "pipeline_check", "fake"]


@dataclass(frozen=True)
class AuditRun:
    """What the auditor produced, and how the run went. Every FindingsBuilder returns one.

    auditor says which auditor wrote the findings: "model" for llm_auditor (a hosted
    model, or any AuditorModel), "pipeline_check" for pipeline_check_auditor's
    scripted model, "fake" for the fake auditor, which runs no model.
    """

    findings: AuditorFindings
    auditor: AuditorKind
    completed: bool
    stop_reason: str
    steps: int
    input_tokens: int
    output_tokens: int
    # The error for each refused submission, in order, as refusal_text keeps it: the
    # error the model was sent, or NOT_SENT_PREFIX + the error when it was held back.
    refusal_reasons: tuple[str, ...]

    @property
    def rejected_submissions(self) -> int:
        """How many submissions were refused: one per reason, so the two cannot differ."""
        return len(self.refusal_reasons)


def refusal_text(
    error: str,
) -> str:
    """A refusal as the record keeps it: the error, cut to MAX_REFUSAL_CHARS."""
    if len(error) <= MAX_REFUSAL_CHARS:
        return error
    return error[: MAX_REFUSAL_CHARS - len(REFUSAL_CUT)] + REFUSAL_CUT


def fake_run(
    findings: AuditorFindings,
) -> AuditRun:
    """The AuditRun of the fake auditor: complete, with no turns, tokens or refusals."""
    return AuditRun(
        findings=findings,
        auditor="fake",
        completed=True,
        stop_reason=FAKE_STOP_REASON,
        steps=0,
        input_tokens=0,
        output_tokens=0,
        refusal_reasons=(),
    )


def _expected_kind(
    auditor_model: str,
) -> tuple[AuditorKind, bool]:
    """The auditor kind and completed flag a report's auditor_model allows.

    Code writes auditor_model in one form per kind: FAKE_AUDITOR_MODEL for the fake,
    FALLBACK_PREFIX + the model's name for a model that stopped, PIPELINE_CHECK_MODEL
    + "; auditor prompt v..." for the pipeline check, and "<model>; auditor prompt v..."
    for a model whose findings were accepted.
    """
    if auditor_model == FAKE_AUDITOR_MODEL:
        return "fake", True
    if auditor_model.startswith(FALLBACK_PREFIX):
        return "model", False
    if auditor_model.startswith(f"{PIPELINE_CHECK_MODEL}; "):
        return "pipeline_check", True
    return "model", True


class AuditRunRecord(BaseModel):
    """The saved audit-run.json: how the audit behind one saved report went."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2, 3] = AUDIT_RUN_VERSION
    report_id: str = Field(min_length=1)
    report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    auditor: AuditorKind = Field(
        description="model: llm_auditor ran an AuditorModel (the team's hosted model). "
        "pipeline_check: pipeline_check_auditor's scripted model, which reads no traces. "
        "fake: the fake auditor wrote the findings and no model ran."
    )
    auditor_model: str = Field(min_length=1, description="The report's audit.auditor_model.")
    completed: bool = Field(
        description="The auditor's findings were accepted. False means a model stopped "
        "and the report holds the fake auditor's fallback findings."
    )
    stop_reason: str = Field(min_length=1)
    steps: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    rejected_submissions: int = Field(ge=0)
    refusal_reasons: list[str] | None = Field(
        default=None,
        description="Version 3: the error for each refused submission, in order, each at "
        f"most {MAX_REFUSAL_CHARS} characters. It is the error the model was sent, or starts "
        f"with {NOT_SENT_PREFIX!r} when the turn was full and the model was told only to "
        "call again. None in a version 2 record, which did not keep them.",
    )

    def _check_refusals(self) -> None:
        reasons = self.refusal_reasons
        if self.schema_version == 2:
            if reasons is not None:
                raise ValueError("a version 2 record has no refusal_reasons")
            return
        if reasons is None or len(reasons) != self.rejected_submissions:
            raise ValueError(
                f"refusal_reasons must hold one error per refused submission "
                f"({self.rejected_submissions}), got "
                f"{'none' if reasons is None else len(reasons)}"
            )
        if any(not reason or len(reason) > MAX_REFUSAL_CHARS for reason in reasons):
            raise ValueError(f"each refusal reason is 1 to {MAX_REFUSAL_CHARS} characters")

    @model_validator(mode="after")
    def _check(self) -> "AuditRunRecord":
        self._check_refusals()
        if self.auditor == "fake":
            used = (self.steps, self.input_tokens, self.output_tokens, self.rejected_submissions)
            if not self.completed or any(used) or self.stop_reason != FAKE_STOP_REASON:
                raise ValueError(
                    "a fake audit runs no model: completed, with no turns, tokens or "
                    f"refused submissions, and stop_reason {FAKE_STOP_REASON!r}"
                )
        elif self.steps < 1:
            raise ValueError("an audit that runs a model takes at least one turn")
        expected = _expected_kind(self.auditor_model)
        if (self.auditor, self.completed) != expected:
            raise ValueError(
                f"auditor_model {self.auditor_model!r} is written for auditor="
                f"{expected[0]!r}, completed={expected[1]}, but the record says "
                f"auditor={self.auditor!r}, completed={self.completed}"
            )
        return self

    @property
    def investigated(self) -> bool:
        """A hosted model ran and its findings were accepted: a report eval 3 may judge."""
        return self.auditor == "model" and self.completed


def audit_run_record(
    report: Report,
    report_bytes: bytes,
    run: AuditRun,
) -> AuditRunRecord:
    """The record for a report, from the run that wrote its findings.

    Args:
        report: The report.
        report_bytes: report.json's bytes as written, for its SHA-256.
        run: The AuditRun its FindingsBuilder returned.

    Returns:
        The record to save as audit-run.json.

    Raises:
        ValueError: If the run's findings are not the report's, or the run's kind and
            outcome do not fit the report's auditor_model (a pydantic ValidationError).
    """
    if run.findings != report.audit:
        raise ValueError("the audit run's findings are not the report's")
    return AuditRunRecord(
        report_id=report.report_id,
        report_sha256=hashlib.sha256(report_bytes).hexdigest(),
        auditor=run.auditor,
        auditor_model=report.audit.auditor_model,
        completed=run.completed,
        stop_reason=run.stop_reason,
        steps=run.steps,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        rejected_submissions=run.rejected_submissions,
        refusal_reasons=list(run.refusal_reasons),
    )


def load_audit_run(
    run_dir: Path,
) -> AuditRunRecord:
    """Load how the audit behind a saved report went, checked against that report.

    Args:
        run_dir: The comparison folder holding report.json and audit-run.json.

    Returns:
        The checked record. Use `investigated` to tell an accepted hosted-model audit
        from a fallback, a pipeline check, or a fake one.

    Raises:
        FileNotFoundError: If either file is missing. A report with no record has an
            unknown audit and must not be counted as investigated.
        ValueError: If the record does not load, claims a kind or outcome its report's
            auditor_model does not allow, or names another report or other report bytes
            than the report.json in run_dir.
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
