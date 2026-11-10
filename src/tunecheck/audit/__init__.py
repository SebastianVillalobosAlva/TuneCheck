"""Audit's public interface. Other sections import from here, not from submodules.

At the end of a run, Platform calls:
    path = write_report(
        run_dir,
        candidate_source="sealed",
        dataset_revision=None,
        sealed_mapping_sha256=mapping_digest,
    )
    report = load_report(run_dir)  # Later, checked again.

With the auditor agent, pass auditor=llm_auditor(model_for, max_steps=..., max_tokens=...),
where model_for() gives a fresh AuditorModel for the team's hosted model.
"""

from tunecheck.audit.auditor import (
    AuditorCall,
    AuditorModel,
    AuditorTurn,
    ScriptedAuditorModel,
    llm_auditor,
    pipeline_check_auditor,
)
from tunecheck.audit.fake_auditor import (
    REPORT_FILE,
    FindingsBuilder,
    build_report,
    fake_findings,
    load_report,
    save_report,
    write_report,
)
from tunecheck.audit.scores import SCORES_VERSION

__all__ = [
    "REPORT_FILE",
    "SCORES_VERSION",
    "AuditorCall",
    "AuditorModel",
    "AuditorTurn",
    "FindingsBuilder",
    "ScriptedAuditorModel",
    "llm_auditor",
    "pipeline_check_auditor",
    "build_report",
    "fake_findings",
    "load_report",
    "save_report",
    "write_report",
]
