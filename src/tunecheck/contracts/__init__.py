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
    AuditorFindings,
    EpisodeRef,
    Finding,
    MetricComparison,
    Report,
    ReportVersions,
    ScoreSummary,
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
    "ActionRecord",
    "AppendEffect",
    "AuditorFindings",
    "Case",
    "Episode",
    "EpisodeRef",
    "EpisodeStatus",
    "EscalationRule",
    "ExpectedOutcome",
    "Finding",
    "Message",
    "MetricComparison",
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
]
