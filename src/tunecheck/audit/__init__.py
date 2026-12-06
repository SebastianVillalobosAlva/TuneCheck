"""Audit's public interface. Other sections import from here, not from submodules.

At the end of a run, Platform calls:
    path = write_report(
        run_dir,
        candidate_source="sealed",
        dataset_revision=None,
        sealed_mapping_sha256=mapping_digest,
        k=k,  # Lost cases that flag the candidate. A frozen suite needs it.
    )
    report = load_report(run_dir)  # Later, checked again.

For a run on a draft other than the workflow's hand-written one, such as the eval
builder's draft at EVAL_DRAFT, also pass draft_suite=<the Suite the run used>; Platform
reads it from where EVAL_DRAFT saved it. Audit checks it against the run's suite_ref and
recomputes its expected outcomes.

With the auditor agent, pass auditor=llm_auditor(model_for, max_steps=..., max_tokens=...),
where model_for() gives a fresh AuditorModel. For the agents' model (decision 0009), pass
auditor_model_from_env, which reads the server and the model's revision from .env.

write_report also saves audit-run.json. To learn how the audit went (agent or fake,
finished or fallback, turns and tokens):
    record = load_audit_run(run_dir)  # Checked against report.json.
    record.investigated  # True only for an agent audit whose findings were accepted.
"""

from tunecheck.audit.auditor import (
    AuditorCall,
    AuditorModel,
    AuditorTurn,
    ScriptedAuditorModel,
    llm_auditor,
    pipeline_check_auditor,
)
from tunecheck.audit.baseline_prompt import (
    WELL_PROMPTED_VARIANT,
    WRITTEN_FOR_EXPECTED_VERSIONS,
    WRITTEN_FOR_SCORER_VERSION,
    check_well_prompted_run,
    check_written_for,
    register_well_prompted,
    well_prompted_system_prompt,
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
from tunecheck.audit.flag import FLAG_RULE_VERSION, compute_flag
from tunecheck.audit.k_choice import (
    CHOOSE_K_VERSION,
    ControlLoss,
    ControlRun,
    KChoice,
    KConditions,
    choose_k,
    recheck_k_choice,
)
from tunecheck.audit.openai_auditor import (
    AuditorServerError,
    OpenAICompatibleAuditor,
    auditor_model_from_env,
)
from tunecheck.audit.run_record import (
    AUDIT_RUN_FILE,
    AUDIT_RUN_VERSION,
    AuditRun,
    AuditRunRecord,
    load_audit_run,
)
from tunecheck.audit.scores import SCORES_VERSION

__all__ = [
    "AUDIT_RUN_FILE",
    "AUDIT_RUN_VERSION",
    "CHOOSE_K_VERSION",
    "FLAG_RULE_VERSION",
    "REPORT_FILE",
    "SCORES_VERSION",
    "WELL_PROMPTED_VARIANT",
    "WRITTEN_FOR_EXPECTED_VERSIONS",
    "WRITTEN_FOR_SCORER_VERSION",
    "AuditRun",
    "AuditRunRecord",
    "AuditorCall",
    "AuditorModel",
    "AuditorServerError",
    "AuditorTurn",
    "ControlLoss",
    "ControlRun",
    "FindingsBuilder",
    "KChoice",
    "KConditions",
    "OpenAICompatibleAuditor",
    "ScriptedAuditorModel",
    "auditor_model_from_env",
    "build_report",
    "check_well_prompted_run",
    "check_written_for",
    "choose_k",
    "compute_flag",
    "fake_findings",
    "llm_auditor",
    "load_audit_run",
    "load_report",
    "pipeline_check_auditor",
    "recheck_k_choice",
    "register_well_prompted",
    "save_report",
    "well_prompted_system_prompt",
    "write_report",
]
