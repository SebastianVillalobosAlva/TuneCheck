"""Shared data contracts. Import from here, not from the submodules.

Draft v1 of the Sandbox schemas and Platform's RunConfig. Platform (RunState),
Training (ArtifactRef), and Audit (Report) add theirs alongside.
"""

from tunecheck.contracts.episode import (
    ActionRecord,
    Episode,
    EpisodeStatus,
    Message,
    StateChange,
)
from tunecheck.contracts.run import CandidateConfig, EvalConfig, RunConfig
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
    "CandidateConfig",
    "Case",
    "Episode",
    "EpisodeStatus",
    "EscalationRule",
    "EvalConfig",
    "ExpectedOutcome",
    "Message",
    "ParamSpec",
    "PermissionRule",
    "ReadEffect",
    "RequestedAction",
    "RunConfig",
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
