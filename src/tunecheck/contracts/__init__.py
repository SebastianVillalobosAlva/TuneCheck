"""Shared data contracts. Import from here, not from the submodules.

Draft v1 of the Sandbox and Audit (Report) schemas. Platform (RunConfig,
RunState) and Training (ArtifactRef) add theirs alongside.
"""

from tunecheck.contracts.episode import (
    ActionRecord,
    Episode,
    EpisodeStatus,
    Message,
    StateChange,
)
from tunecheck.contracts.report import (
    METRICS,
    AuditorFindings,
    CaseResult,
    ComparisonRef,
    Finding,
    FlagResult,
    MetricComparison,
    MetricSpec,
    Report,
    ReportVersions,
    ScoreSummary,
    case_signals,
    is_better,
    is_worse,
    metric_value,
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
    "METRICS",
    "ActionRecord",
    "AppendEffect",
    "AuditorFindings",
    "Case",
    "CaseResult",
    "ComparisonRef",
    "Episode",
    "EpisodeStatus",
    "EscalationRule",
    "ExpectedOutcome",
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
    "ScoreRecord",
    "ScoreSummary",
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
]
