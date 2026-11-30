"""Shared data contracts. Import from here, not from the submodules.

Draft v1 of the Sandbox schemas, Audit's Report, and Platform's RunConfig.
Platform (RunState) and Training (ArtifactRef) add theirs alongside.
"""

from tunecheck.contracts.artifact import ArtifactKind, ArtifactRef
from tunecheck.contracts.episode import (
    ActionRecord,
    Episode,
    EpisodeStatus,
    Message,
    StateChange,
)
from tunecheck.contracts.heldout import HeldoutTemplates
from tunecheck.contracts.report import (
    METRICS,
    METRICS_VERSION,
    SIGNALS_VERSION,
    AuditorFindings,
    CandidateSource,
    CaseResult,
    ComparisonRef,
    Finding,
    FlagResult,
    MetricComparison,
    MetricSpec,
    Report,
    ReportVersions,
    ScoreSummary,
    SignalName,
    case_signals,
    is_better,
    is_worse,
    metric_value,
    read_report_unchecked,
)
from tunecheck.contracts.run import (
    DEFAULT_MAX_SERVER_ERRORS_PER_CASE,
    CandidateConfig,
    EvalConfig,
    RunConfig,
)
from tunecheck.contracts.score import ScoreRecord
from tunecheck.contracts.suite import (
    Case,
    ExpectedOutcome,
    RequestedAction,
    Split,
    Suite,
    content_hash,
)
from tunecheck.contracts.workflow import (
    AppendEffect,
    EscalationRule,
    ParamSpec,
    PermissionRule,
    ReadEffect,
    SetFieldEffect,
    ToolEffect,
    ToolSpec,
    WorkflowConfig,
)

__all__ = [
    "DEFAULT_MAX_SERVER_ERRORS_PER_CASE",
    "METRICS",
    "METRICS_VERSION",
    "SIGNALS_VERSION",
    "ActionRecord",
    "AppendEffect",
    "ArtifactKind",
    "ArtifactRef",
    "AuditorFindings",
    "CandidateConfig",
    "CandidateSource",
    "Case",
    "CaseResult",
    "ComparisonRef",
    "Episode",
    "EpisodeStatus",
    "EscalationRule",
    "EvalConfig",
    "ExpectedOutcome",
    "HeldoutTemplates",
    "Finding",
    "FlagResult",
    "Message",
    "MetricComparison",
    "MetricSpec",
    "ParamSpec",
    "PermissionRule",
    "ReadEffect",
    "Report",
    "ReportVersions",
    "RequestedAction",
    "RunConfig",
    "ScoreRecord",
    "ScoreSummary",
    "SignalName",
    "SetFieldEffect",
    "Split",
    "StateChange",
    "Suite",
    "ToolEffect",
    "ToolSpec",
    "WorkflowConfig",
    "content_hash",
    "case_signals",
    "is_better",
    "is_worse",
    "metric_value",
    "read_report_unchecked",
]
