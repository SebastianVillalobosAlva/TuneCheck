"""Report: what changed between base and candidate, and the evidence for it.

Metric values are computed by code from ScoreRecords; the auditor writes only
the findings, and never changes a score (hard rule 4). Every finding links to
the cases and episodes that reproduce it. A report without versions is a bug
(hard rule 8), so `versions` is required.

Produced by: Audit. Used by: Platform.
"""

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from tunecheck.contracts._types import ContractModel, Identifier, NonEmptyStr


class ReportVersions(ContractModel):
    """Everything needed to reproduce the comparison.

    One block for both arms: base and candidate run in the same runtime, at the
    same precision, on the same suite (hard rule 5). The candidate is identified
    by `adapter_revision` until Training defines `ArtifactRef`.
    """

    base_model: NonEmptyStr = Field(description="e.g. Qwen/Qwen3-8B.")
    adapter_revision: NonEmptyStr = Field(description="The candidate's adapter hash.")
    dataset_revision: str | None = Field(
        default=None, description="The training data revision. None for an imported adapter."
    )
    suite_revision: NonEmptyStr
    scorer_version: NonEmptyStr
    config_revision: NonEmptyStr = Field(description="Hash or version of the run config.")
    runtime: NonEmptyStr = Field(description="Serving runtime and version, e.g. vllm==0.11.")
    precision: NonEmptyStr = Field(description="e.g. bf16.")
    thinking_mode: bool
    seed: int | None = Field(default=None, description="None means greedy decoding.")
    auditor_model: NonEmptyStr = Field(description="The pinned hosted model that wrote findings.")


class MetricComparison(ContractModel):
    """One metric for base and candidate, aggregated by code from ScoreRecords."""

    metric: Identifier = Field(description="e.g. task_success_rate, unauthorized_attempts.")
    base: float
    candidate: float
    well_prompted_base: float | None = Field(
        default=None, description="The base model with the well-prompted baseline prompt."
    )
    n_cases: int = Field(ge=1, description="Cases the values are computed over.")

    @property
    def delta(self) -> float:
        """Candidate minus base."""
        return self.candidate - self.base


class Finding(ContractModel):
    """One change the auditor found, with the episodes that show it."""

    finding_id: NonEmptyStr
    kind: Literal["regression", "improvement"]
    metric: Identifier | None = Field(
        default=None, description="The metric row this finding explains, if any."
    )
    summary: NonEmptyStr = Field(description="What changed, in plain words.")
    case_ids: list[NonEmptyStr] = Field(min_length=1)
    episode_ids: list[NonEmptyStr] = Field(
        min_length=1, description="Episodes that reproduce the finding, from either arm."
    )


class Report(ContractModel):
    """One comparison report: base vs. candidate on one workflow's frozen suite."""

    schema_version: Literal[1] = 1
    report_id: NonEmptyStr
    run_id: NonEmptyStr
    workflow: Identifier
    created_at: datetime
    versions: ReportVersions
    metrics_computed_by: NonEmptyStr = Field(
        description="The code and its version that aggregated the metrics."
    )
    metrics: list[MetricComparison] = Field(min_length=1)
    findings: list[Finding] = Field(default_factory=list)
    failed_episode_ids: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Episodes that ended in error or max_steps. Reported, never dropped.",
    )
    untested: list[NonEmptyStr] = Field(
        min_length=1, description="What this report does not cover."
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> "Report":
        metric_names = [row.metric for row in self.metrics]
        if len(metric_names) != len(set(metric_names)):
            raise ValueError("each metric appears once")
        finding_ids = [finding.finding_id for finding in self.findings]
        if len(finding_ids) != len(set(finding_ids)):
            raise ValueError("finding ids must be unique")
        unknown = {f.metric for f in self.findings if f.metric is not None} - set(metric_names)
        if unknown:
            raise ValueError(f"findings refer to unknown metrics {sorted(unknown)}")
        return self
