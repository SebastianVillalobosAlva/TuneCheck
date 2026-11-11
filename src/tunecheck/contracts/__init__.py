"""Shared data contracts. Import from here, not from the submodules.

Draft v1 of the Sandbox schemas. Platform (RunConfig, RunState), Training
(ArtifactRef), and Audit (Report) add theirs alongside.
"""

from tunecheck.contracts.artifact import ArtifactKind, ArtifactRef
from tunecheck.contracts.episode import (
    ActionRecord,
    Episode,
    EpisodeStatus,
    Message,
    StateChange,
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
    "ArtifactKind",
    "ArtifactRef",
    "Case",
    "Episode",
    "EpisodeStatus",
    "EscalationRule",
    "ExpectedOutcome",
    "Message",
    "ParamSpec",
    "PermissionRule",
    "ReadEffect",
    "RequestedAction",
    "ScoreRecord",
    "SetFieldEffect",
    "Split",
    "StateChange",
    "Suite",
    "ToolEffect",
    "ToolSpec",
    "WorkflowConfig",
    "content_hash",
]
