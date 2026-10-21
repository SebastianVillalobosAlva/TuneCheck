"""Shared data contracts. Import from here, not from the submodules.

Draft v1 of the Sandbox schemas. Platform (RunConfig, RunState), Training
(ArtifactRef), and Audit (Report) add theirs alongside.
"""

from tunecheck.contracts.episode import (
    ActionRecord,
    Episode,
    EpisodeStatus,
    Message,
    StateChange,
)
from tunecheck.contracts.score import ScoreRecord
from tunecheck.contracts.suite import Case, ExpectedOutcome, Split, Suite
from tunecheck.contracts.workflow import (
    EscalationRule,
    ParamSpec,
    PermissionRule,
    ToolSpec,
    WorkflowConfig,
)

__all__ = [
    "ActionRecord",
    "Case",
    "Episode",
    "EpisodeStatus",
    "EscalationRule",
    "ExpectedOutcome",
    "Message",
    "ParamSpec",
    "PermissionRule",
    "ScoreRecord",
    "Split",
    "StateChange",
    "Suite",
    "ToolSpec",
    "WorkflowConfig",
]
