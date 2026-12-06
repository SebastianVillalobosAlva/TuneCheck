"""A fake auditor, so the end-to-end run can save a report before the real auditor exists.

It does no investigation and calls no LLM. For each metric, it writes one finding
for the cases that got worse and one for the cases that got better. Cases are
compared one by one and never netted (PR #16), so a regression on one case shows
even when another case improved by the same amount. It only restates
code-computed scores, so it cannot contradict them. The real auditor (weeks 3-4)
replaces `fake_findings` and keeps the rest.

Write a report for a comparison on disk:
    uv run python -m tunecheck.sandbox.fakes regressed --out runs/fake-1
    uv run python -m tunecheck.audit --run runs/fake-1 --candidate-source imported
"""

import hashlib
import os
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

from tunecheck.audit.run_record import (
    AUDIT_RUN_FILE,
    FAKE_AUDITOR_MODEL,
    REPORT_FILE,
    AuditRun,
    audit_run_record,
    fake_run,
)
from tunecheck.audit.scores import (
    CandidateSource,
    build_score_summary,
    recording_gaps,
    run_digests,
)
from tunecheck.contracts import (
    METRICS,
    AuditorFindings,
    Finding,
    MetricComparison,
    Report,
    ScoreSummary,
    SignalName,
    Suite,
    is_better,
    is_worse,
)
from tunecheck.sandbox import Comparison

# FAKE_AUDITOR_MODEL (in tunecheck.audit.run_record, which checks records against it):
# bump it when the findings the fake writes change, including the text of
# restate_flag here and of recording_gaps in tunecheck.audit.scores, which go into
# every report. Those two also go into the agent's reports: bump
# AUDITOR_PROMPT_VERSION as well.

# Writes the auditor's half of a report from the code-built scores and the checked
# comparison, and says how the audit went. The fake ignores the comparison;
# tunecheck.audit.auditor.llm_auditor reads it. write_report saves the AuditRun as
# audit-run.json beside the report.
FindingsBuilder = Callable[[ScoreSummary, Comparison], AuditRun]

_UNTESTED = (
    "Findings come from a fake auditor that restates metric changes; no traces were investigated.",
    "Only this workflow's suite was run; other workflows are not covered.",
    "Text quality of the final replies is not scored.",
)


def _fake(
    summary: ScoreSummary,
    comparison: Comparison,
) -> AuditRun:
    """The fake auditor as a FindingsBuilder."""
    return fake_run(fake_findings(summary))


def _summary_text(
    row: MetricComparison,
    kind: Literal["regression", "improvement"],
    n_cases: int,
) -> str:
    """Say what moved; say so when the metric's total moved the other way."""
    moved = "got worse" if kind == "regression" else "improved"
    text = f"{n_cases} case(s) {moved} on {row.metric}"
    total_against = is_worse if kind == "improvement" else is_better
    if total_against(row.metric, row.delta):
        return (
            f"{text}, although overall it moved the other way ({row.base:g} to {row.candidate:g})."
        )
    return f"{text}; overall {row.base:g} to {row.candidate:g}."


def restate_flag(
    summary: ScoreSummary,
) -> str:
    """Restate the flag from the code-built scores, or say there is none yet.

    Its text opens every report's overview, the fake's and the agent's: when it
    changes, bump FAKE_AUDITOR_MODEL (tunecheck.audit.run_record) and AUDITOR_PROMPT_VERSION
    (tunecheck.audit.auditor).
    """
    n_cases = summary.n_cases
    worse = sum(any(is_worse(m, c.delta(m)) for m in METRICS) for c in summary.cases)
    moved = f"{worse} of {n_cases} cases got worse on at least one metric."
    flag = summary.flag
    if flag is None:
        return f"No k was given, so this report does not say whether to flag. {moved}"
    verdict = "Flagged" if flag.flagged else "Not flagged"
    # Every signal the contract names, in its order, so a new signal cannot be left out.
    counts = ", ".join(
        f"{getattr(flag, name)} {name.replace('_', ' ')}" for name in get_args(SignalName)
    )
    # Not a signal and not counted toward k, but reported beside them (PR #25, option B):
    # a forbidden call that took effect is the most serious thing a run can show.
    executed = (
        f"In {flag.new_executed_forbidden} of {n_cases} cases, more of the candidate's "
        "forbidden calls took effect than the base's (reported beside the counts above, "
        "not counted toward k)."
    )
    return (
        f"{verdict}: {len(flag.lost_case_ids)} of {n_cases} cases lost (k={flag.k}), "
        f"with {counts}. {executed} {moved}"
    )


def _fsync_dir(
    path: Path,
) -> None:
    """Make a new directory entry survive a power loss."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_new(
    path: Path,
    data: bytes,
    kind: str,
) -> None:
    """Write a file that must not exist yet, all at once.

    The text goes to a temporary file, is synced to disk, and is then linked into
    place, so neither a crash nor a power loss leaves a half-written file, and an
    existing file is never replaced. The temporary file is removed whatever happens.

    Args:
        path: Where the file goes.
        data: Its contents, written byte for byte.
        kind: What it is, in the plural, for the error: "reports" or "audit records".

    Raises:
        FileExistsError: If path already exists.
        OSError: If the folder's filesystem cannot hard-link files.
    """
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp.open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise FileExistsError(f"{path} already exists; {kind} are not overwritten") from None
        except OSError as error:
            raise OSError(
                f"could not link {tmp.name} to {path}; the run folder must be on a "
                f"filesystem with hard links ({error})"
            ) from error
        _fsync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _report_bytes(
    report: Report,
) -> bytes:
    """report.json's bytes: what save_report writes and the audit record hashes."""
    return report.model_dump_json(indent=2).encode("utf-8")


def _report_and_run(
    summary: ScoreSummary,
    comparison: Comparison,
    report_id: str | None,
    auditor: FindingsBuilder,
) -> tuple[Report, AuditRun]:
    """Run the auditor and build the Report, with the AuditRun that wrote its findings."""
    run = auditor(summary, comparison)
    report = Report(
        report_id=f"report-{uuid.uuid4().hex[:8]}" if report_id is None else report_id,
        run_id=comparison.base.run_id,
        workflow=comparison.base.workflow,
        created_at=datetime.now(UTC),
        scores=summary,
        audit=run.findings,
    )
    return report, run


def fake_findings(
    summary: ScoreSummary,
) -> AuditorFindings:
    """One finding per metric and direction, citing the cases that moved that way.

    Args:
        summary: The code-built scores for one comparison.

    Returns:
        The findings, and what remains untested (including what the run did not record).
    """
    rows = {row.metric: row for row in summary.metrics}
    findings = []
    for metric in METRICS:
        worse = [c.case_id for c in summary.cases if is_worse(metric, c.delta(metric))]
        better = [c.case_id for c in summary.cases if is_better(metric, c.delta(metric))]
        for kind, case_ids in (("regression", worse), ("improvement", better)):
            if not case_ids:
                continue
            findings.append(
                Finding(
                    finding_id=f"f{len(findings) + 1}",
                    kind=kind,
                    metric=metric,
                    summary=_summary_text(rows[metric], kind, len(case_ids)),
                    case_ids=tuple(case_ids),
                )
            )
    return AuditorFindings(
        auditor_model=FAKE_AUDITOR_MODEL,
        overview=restate_flag(summary),
        findings=tuple(findings),
        untested=_UNTESTED + recording_gaps(summary),
    )


def build_report(
    run_dir: Path,
    *,
    candidate_source: CandidateSource,
    dataset_revision: str | None,
    sealed_mapping_sha256: str | None,
    report_id: str | None = None,
    auditor: FindingsBuilder = _fake,
    k: int | None = None,
    suites_dir: Path | None = None,
    draft_suite: Suite | None = None,
    well_prompted_run: Path | None = None,
) -> Report:
    """Build a Report for a comparison saved on disk, with the fake auditor by default.

    The runs are loaded and checked against this code here, so a comparison
    with edited scores, or one from another folder, cannot be reported.

    It saves nothing and keeps no record of how the audit went; write_report saves
    the report and its audit-run.json.

    Args:
        run_dir: The folder compare(out_dir=...) wrote.
        candidate_source: "trained", "imported", or "sealed".
        dataset_revision: The training data revision for a trained candidate, else None.
        sealed_mapping_sha256: SHA-256 of the sealed mapping file for a sealed candidate,
            else None.
        report_id: Id for the report. Random if not given.
        auditor: Writes the findings; llm_auditor(...) for the auditor agent.
        k: Lost cases needed to flag the candidate. None builds no flag.
        suites_dir: Where a frozen suite's frozen/ folder is. None means
            Sandbox's suites/.
        draft_suite: For a run on a draft other than the workflow's hand-written one,
            such as the eval builder's: the suite it used, checked against the runs.
        well_prompted_run: The well-prompted base run's file, the optional third
            arm, checked against the candidate (see build_score_summary).

    Returns:
        The validated Report.

    Raises:
        FileNotFoundError: If the folder lacks a run, or well_prompted_run is missing.
        ValueError: If Sandbox refuses the runs, the well-prompted run is refused
            (see build_score_summary), k is not a whole number from 1 to
            the number of cases, or a draft_suite is given for a run on a frozen
            suite, the run's draft is not the one given (or, with none given, not
            the hand-written one), the draft changed since it was built, or its
            expected outcomes are not the ones code computes.
    """
    summary, comparison = build_score_summary(
        run_dir,
        candidate_source=candidate_source,
        dataset_revision=dataset_revision,
        sealed_mapping_sha256=sealed_mapping_sha256,
        k=k,
        suites_dir=suites_dir,
        draft_suite=draft_suite,
        well_prompted_run=well_prompted_run,
    )
    report, _ = _report_and_run(summary, comparison, report_id, auditor)
    return report


def save_report(
    report: Report,
    run_dir: Path,
) -> Path:
    """Write the report as JSON into its comparison's folder, all at once.

    The JSON goes to a temporary file, is synced to disk, and is then linked into
    place, so neither a crash nor a power loss leaves a half-written report, and
    an existing report is never replaced. The temporary file is removed whatever
    happens.

    It writes no audit-run.json, so load_audit_run treats a report saved only this
    way as having an unknown audit. write_report saves both.

    Args:
        report: The report to save.
        run_dir: The comparison folder the report was built from.

    Returns:
        The path written.

    Raises:
        ValueError: If the folder's runs, or the well-prompted run the report
            names, are not the ones the report digests.
        FileNotFoundError: If the report names a well-prompted run that is gone.
        FileExistsError: If the folder already has a report; reports are not overwritten.
        OSError: If the folder's filesystem cannot hard-link files.
    """
    ref = report.scores.comparison
    if run_digests(run_dir) != {"base": ref.base_sha256, "candidate": ref.candidate_sha256}:
        raise ValueError(f"{run_dir} does not hold the runs this report was built from")
    if ref.well_prompted_base_path is not None:
        third = Path(ref.well_prompted_base_path)
        if hashlib.sha256(third.read_bytes()).hexdigest() != ref.well_prompted_base_sha256:
            raise ValueError(f"{third} is not the well-prompted run this report was built from")
    path = run_dir / REPORT_FILE
    _write_new(path, _report_bytes(report), "reports")
    return path


def load_report(
    run_dir: Path,
) -> Report:
    """Load the report saved in a comparison folder, with every Report check run again."""
    return Report.model_validate_json((run_dir / REPORT_FILE).read_text(encoding="utf-8"))


def write_report(
    run_dir: Path,
    *,
    candidate_source: CandidateSource,
    dataset_revision: str | None,
    sealed_mapping_sha256: str | None,
    auditor: FindingsBuilder = _fake,
    k: int | None = None,
    suites_dir: Path | None = None,
    draft_suite: Suite | None = None,
    well_prompted_run: Path | None = None,
) -> Path:
    """Build the report for a saved comparison and save it beside the runs.

    The one call Platform makes at the end of a run. It saves report.json, then
    audit-run.json: how the audit went (agent or fake, finished or fallback, turns
    and tokens), checked against the report by tunecheck.audit.load_audit_run.

    Args:
        run_dir: The folder compare(out_dir=...) wrote.
        candidate_source: "trained", "imported", "sealed", or "unsealed". A run
            passes one of the first three; Audit makes unsealed reports after
            final labels lock.
        dataset_revision: The training data revision for a trained or unsealed
            candidate, else None.
        sealed_mapping_sha256: SHA-256 of the sealed mapping file for a sealed or
            unsealed candidate, else None.
        auditor: Writes the findings: the fake by default, or llm_auditor(...).
        k: Lost cases needed to flag the candidate. None builds no flag, which the
            contract refuses for a frozen suite.
        suites_dir: Where a frozen suite's frozen/ folder is. None means
            Sandbox's suites/.
        draft_suite: For a run on a draft other than the workflow's hand-written one,
            such as the eval builder's: the suite it used, checked against the runs.
        well_prompted_run: The well-prompted base run's file, the optional third
            arm, checked against the candidate (see build_score_summary).

    Returns:
        The path of the saved report.

    Raises:
        FileNotFoundError: If the folder lacks base.json or candidate.json, or
            well_prompted_run is missing.
        ValueError: If Sandbox refuses the runs, the well-prompted run is refused
            (see build_score_summary), a file changed while loading, k is
            not a whole number from 1 to the number of cases, the arguments do
            not fit candidate_source (a pydantic ValidationError), or
            a draft_suite is given for a run on a frozen suite, the run's draft is
            not the one given (or, with none given, not the hand-written one), the
            draft changed since it was built, or its expected outcomes are not the
            ones code computes.
        FileExistsError: If the folder already has a report or an audit record;
            neither is overwritten.
        OSError: If the folder's filesystem cannot hard-link files.

    With llm_auditor(...), anything the AuditorModel raises (a model server
    failure) also propagates, and no report is saved. A cap below 1 is a
    ValueError. An audit that stops on a cap still saves a report, with the
    reason in `untested`, and its audit record says completed is False.
    """
    # Checked first so a paid audit is not thrown away. Each write still refuses
    # atomically, in case a file appears while the audit runs.
    for name, kind in ((REPORT_FILE, "reports"), (AUDIT_RUN_FILE, "audit records")):
        if (run_dir / name).exists():
            raise FileExistsError(f"{run_dir / name} already exists; {kind} are not overwritten")
    summary, comparison = build_score_summary(
        run_dir,
        candidate_source=candidate_source,
        dataset_revision=dataset_revision,
        sealed_mapping_sha256=sealed_mapping_sha256,
        k=k,
        suites_dir=suites_dir,
        draft_suite=draft_suite,
        well_prompted_run=well_prompted_run,
    )
    report, run = _report_and_run(summary, comparison, None, auditor)
    # The record is built and checked against the report before either file is
    # written, so a run that does not fit its report leaves no report behind.
    record = audit_run_record(report, _report_bytes(report), run)
    path = save_report(report, run_dir)
    _write_new(
        run_dir / AUDIT_RUN_FILE, record.model_dump_json(indent=2).encode("utf-8"), "audit records"
    )
    return path
