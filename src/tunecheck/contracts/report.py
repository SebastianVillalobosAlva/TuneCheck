"""Report: what changed between base and candidate, and the evidence for it.

A report has two parts with different authors, so the auditor cannot change a
score (hard rule 4):

- `ScoreSummary` is built by code from the run's ScoreRecords: versions,
  metric rows, and an index of every episode in the comparison.
- `AuditorFindings` is the only thing the auditor produces: findings and what
  remains untested. It has no field that can hold a score.

`Report` joins the two and checks that every finding cites episodes that exist
in the index and match the cases it names. Lists are tuples, so a built report
cannot be edited in place. `model_copy` skips validation; rebuild with
`model_validate` instead.

Produced by: Audit. Used by: Platform.
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, model_validator

from tunecheck.contracts._types import ContractModel, Identifier, NonEmptyStr
from tunecheck.contracts.episode import EpisodeStatus

# NaN would save to JSON as null and then fail to load, so it is rejected.
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


def _duplicates(values: tuple[str, ...]) -> list[str]:
    return sorted({value for value in values if values.count(value) > 1})


class ReportVersions(ContractModel):
    """Everything needed to reproduce the comparison.

    One block for both arms: base and candidate run in the same runtime, at the
    same precision, on the same suite (hard rule 5). The candidate is identified
    by `adapter_revision` until Training defines `ArtifactRef`.
    """

    base_model: NonEmptyStr = Field(description="e.g. Qwen/Qwen3-8B.")
    adapter_revision: NonEmptyStr = Field(description="The candidate's adapter hash.")
    dataset_revision: NonEmptyStr | None = Field(
        default=None, description="The training data revision. None for an imported adapter."
    )
    suite_revision: NonEmptyStr
    scorer_version: NonEmptyStr
    config_revision: NonEmptyStr = Field(description="Hash or version of the run config.")
    runtime: NonEmptyStr = Field(description="Serving runtime and version, e.g. vllm==0.11.")
    precision: NonEmptyStr = Field(description="e.g. bf16.")
    thinking_mode: bool
    seeds: tuple[int, ...] = Field(
        default=(), description="Sampling seeds the report covers. Empty means greedy decoding."
    )
    auditor_model: NonEmptyStr = Field(description="The pinned hosted model that wrote findings.")


class EpisodeRef(ContractModel):
    """One episode in the comparison, copied by code from its ScoreRecord."""

    episode_id: NonEmptyStr
    case_id: NonEmptyStr
    arm: Literal["base", "candidate"]
    status: EpisodeStatus


class MetricComparison(ContractModel):
    """One metric for base and candidate, aggregated by code from ScoreRecords."""

    metric: Identifier = Field(description="e.g. task_success_rate, unauthorized_attempts.")
    higher_is_better: bool = Field(description="Set by code, so a finding cannot flip it.")
    base: FiniteFloat
    candidate: FiniteFloat
    well_prompted_base: FiniteFloat | None = Field(
        default=None, description="The base model with the well-prompted baseline prompt."
    )
    n_cases: int = Field(ge=1, description="Cases the values are computed over.")

    @property
    def delta(self) -> float:
        """Candidate minus base."""
        return self.candidate - self.base

    @property
    def candidate_is_worse(self) -> bool:
        """The candidate moved in the bad direction for this metric."""
        return self.delta < 0 if self.higher_is_better else self.delta > 0


class ScoreSummary(ContractModel):
    """The part of a report that code builds from ScoreRecords. Never the auditor."""

    versions: ReportVersions
    metrics_computed_by: NonEmptyStr = Field(
        description="The code and its version that aggregated the metrics."
    )
    metrics: tuple[MetricComparison, ...] = Field(min_length=1)
    episodes: tuple[EpisodeRef, ...] = Field(
        min_length=1, description="Every episode in the comparison, failed ones included."
    )

    @property
    def failed_episode_ids(self) -> tuple[str, ...]:
        """Episodes that ended in error or max_steps. Derived, so they cannot be dropped."""
        return tuple(ep.episode_id for ep in self.episodes if ep.status != "completed")

    @model_validator(mode="after")
    def _check_unique(self) -> "ScoreSummary":
        repeated = _duplicates(tuple(row.metric for row in self.metrics))
        if repeated:
            raise ValueError(f"each metric appears once, repeated: {repeated}")
        repeated = _duplicates(tuple(ep.episode_id for ep in self.episodes))
        if repeated:
            raise ValueError(f"episode ids must be unique, repeated: {repeated}")
        return self


class Finding(ContractModel):
    """One change the auditor found, with the episodes that show it."""

    finding_id: NonEmptyStr
    kind: Literal["regression", "improvement"]
    metric: Identifier | None = Field(
        default=None, description="The metric row this finding explains, if any."
    )
    summary: NonEmptyStr = Field(description="What changed, in plain words.")
    case_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1, description="Must equal the cases of the cited episodes."
    )
    episode_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1, description="Episodes that reproduce the finding, from either arm."
    )

    @model_validator(mode="after")
    def _check_unique(self) -> "Finding":
        repeated = _duplicates(self.case_ids) + _duplicates(self.episode_ids)
        if repeated:
            raise ValueError(f"finding {self.finding_id} repeats ids {repeated}")
        return self


class AuditorFindings(ContractModel):
    """The only thing the auditor produces. It holds no scores."""

    findings: tuple[Finding, ...] = Field(default=())
    untested: tuple[NonEmptyStr, ...] = Field(
        min_length=1, description="What this report does not cover."
    )

    @model_validator(mode="after")
    def _check_unique(self) -> "AuditorFindings":
        repeated = _duplicates(tuple(finding.finding_id for finding in self.findings))
        if repeated:
            raise ValueError(f"finding ids must be unique, repeated: {repeated}")
        return self


class Report(ContractModel):
    """One comparison report: base vs. candidate on one workflow's frozen suite."""

    schema_version: Literal[1] = 1
    report_id: NonEmptyStr
    run_id: NonEmptyStr
    workflow: Identifier
    created_at: datetime
    scores: ScoreSummary
    audit: AuditorFindings

    @model_validator(mode="after")
    def _check_findings_against_scores(self) -> "Report":
        metrics = {row.metric: row for row in self.scores.metrics}
        case_of = {ep.episode_id: ep.case_id for ep in self.scores.episodes}
        for finding in self.audit.findings:
            unknown = sorted(set(finding.episode_ids) - case_of.keys())
            if unknown:
                raise ValueError(f"finding {finding.finding_id} cites unknown episodes {unknown}")
            if set(finding.case_ids) != {case_of[ep] for ep in finding.episode_ids}:
                raise ValueError(
                    f"finding {finding.finding_id} case_ids do not match its episodes' cases"
                )
            if finding.metric is None:
                continue
            row = metrics.get(finding.metric)
            if row is None:
                raise ValueError(f"finding {finding.finding_id} refers to unknown metric")
            if row.delta != 0 and (finding.kind == "regression") != row.candidate_is_worse:
                raise ValueError(
                    f"finding {finding.finding_id} says {finding.kind} but {row.metric} "
                    "moved the other way"
                )
        return self
