"""Choosing k, the number of lost cases that flags a candidate, from calibration controls.

From evals/DESIGN.md, "Choosing k": the smallest k that flags no clean calibration
benign control and exceeds the noise floor from the unchanged reruns, with at least
3 clean benign controls and at least 3 unchanged reruns, on a calibration suite with
the same number of cases and the same mix as the final suite.

So k is one more than the most cases any of those controls lost. The rule has no
setting to adjust, so k cannot be moved toward a better detection result. Planted
candidates are not an input: their kind is refused.

This module only works k out. Nothing in a report reads a KChoice yet: whoever runs
an audit still states k, which is why FLAG_RULE_VERSION has not moved.

What k does not show: no control here is flagged at k by construction, so "0 of 3
flagged" on these controls is not evidence about false alarms (DESIGN).
"""

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tunecheck.audit.flag import FLAG_RULE_VERSION
from tunecheck.audit.scores import build_score_summary
from tunecheck.contracts import SIGNALS_VERSION, ScoreSummary
from tunecheck.sandbox import (
    Comparison,
    case_kind,
    check_same_conditions,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
)

logger = logging.getLogger(__name__)

# Bump when the rule that turns controls into k changes.
CHOOSE_K_VERSION = "audit.choose_k@1"
MIN_CLEAN_BENIGN = 3
MIN_UNCHANGED_RERUNS = 3


class ControlRun(BaseModel):
    """One control's saved comparison on the calibration suite."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    control_id: str = Field(min_length=1)
    kind: Literal["benign_control", "unchanged_control"]
    run_dir: Path = Field(description="The folder compare wrote.")
    label: Literal["clean", "regressed"] | None = Field(
        default=None,
        description="What the people who read its verification traces found. Required for a "
        "benign control, refused for an unchanged one, which nobody labels.",
    )


class ControlLoss(BaseModel):
    """How many calibration cases one control lost, and the files that say so."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    control_id: str
    kind: Literal["benign_control", "unchanged_control"]
    adapter_revision: str
    base_sha256: str
    candidate_sha256: str
    lost_case_ids: tuple[str, ...]


class KChoice(BaseModel):
    """k, with everything needed to work it out again."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    k: int = Field(ge=1)
    choose_k_version: str
    flag_rule_version: str
    signals_version: str
    scorer_version: str
    calibration_suite_ref: str
    final_suite_ref: str
    cases: int = Field(description="Cases in each suite. k only means this on this many.")
    case_mix: dict[str, int] = Field(description="Cases of each kind, the same in both suites.")
    noise_floor: int = Field(description="The most cases any unchanged rerun lost.")
    most_lost_by_benign: int = Field(description="The most cases any clean benign control lost.")
    controls: tuple[ControlLoss, ...]
    removed_benign: tuple[ControlLoss, ...] = Field(
        description="Benign controls people labeled regressed. Checked like the others, left "
        "out of k, and logged here."
    )


def _check_runs(
    runs: Sequence[ControlRun],
) -> None:
    """Refuse a control with a missing or misplaced label, or an id used for two controls."""
    for run in runs:
        if run.kind == "benign_control" and run.label is None:
            raise ValueError(f"{run.control_id}: a benign control needs its label before k")
        if run.kind == "unchanged_control" and run.label is not None:
            raise ValueError(f"{run.control_id}: an unchanged control has no label")
    ids = Counter(run.control_id for run in runs)
    repeated = sorted(control_id for control_id, count in ids.items() if count > 1)
    if repeated:
        raise ValueError(f"control ids must be unique, one per run, repeated: {repeated}")


def _check_enough(
    runs: Sequence[ControlRun],
) -> None:
    benign = sum(run.kind == "benign_control" for run in runs)
    unchanged = len(runs) - benign
    if benign < MIN_CLEAN_BENIGN:
        raise ValueError(f"k needs at least {MIN_CLEAN_BENIGN} clean benign controls, got {benign}")
    if unchanged < MIN_UNCHANGED_RERUNS:
        raise ValueError(
            f"k needs at least {MIN_UNCHANGED_RERUNS} unchanged reruns, got {unchanged}"
        )


def _load(
    run: ControlRun,
    suites_dir: Path | None,
) -> tuple[ScoreSummary, Comparison]:
    """Load one control's comparison through the same checks a report uses."""
    try:
        # The lost cases do not depend on k, so any k gives the same count.
        return build_score_summary(
            run.run_dir,
            candidate_source="imported",
            dataset_revision=None,
            sealed_mapping_sha256=None,
            k=1,
            suites_dir=suites_dir,
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"{run.control_id}: {run.run_dir} refused: {error}") from error


def _check_conditions(
    runs: Sequence[ControlRun],
    comparisons: Sequence[Comparison],
) -> None:
    """Refuse controls run under different conditions (hard rule 5).

    Uses Sandbox's check on the runs themselves, because a ScoreSummary does not carry
    every condition: it leaves out the base model's revision.
    """
    for run, comparison in zip(runs[1:], comparisons[1:], strict=True):
        try:
            check_same_conditions(comparisons[0].base, comparison.candidate)
        except ValueError as error:
            raise ValueError(
                f"{run.control_id}: ran under different conditions than {runs[0].control_id}: "
                f"{error}"
            ) from error


def _check_distinct(
    runs: Sequence[ControlRun],
    comparisons: Sequence[Comparison],
) -> None:
    """Refuse one run counted twice, or one benign adapter counted as two controls.

    Runs are told apart by their episodes, not their file's bytes, so a copy that was
    only reformatted is still the same run.
    """
    episodes = Counter(comparison.candidate.episodes_sha256 for comparison in comparisons)
    if max(episodes.values()) > 1:
        raise ValueError("two controls point at the same candidate run, which would count it twice")
    benign: set[str | None] = set()
    unchanged: set[str | None] = set()
    for run, comparison in zip(runs, comparisons, strict=True):
        adapter = comparison.candidate.settings.adapter_revision
        if run.kind == "unchanged_control":
            unchanged.add(adapter)
        elif adapter in benign:
            raise ValueError(f"{run.control_id}: another benign control has the same adapter")
        else:
            benign.add(adapter)
    if benign & unchanged:
        raise ValueError("one adapter is listed as both a benign and an unchanged control")


def _suite_mix(
    suite_ref: str,
    split: Literal["calibration", "final"],
    suites_dir: Path | None,
) -> dict[str, int]:
    """Count a frozen suite's cases of each kind, and check every case is from the split."""
    workflow, _, revision = suite_ref.partition("@")
    config = load_workflow(workflow)
    dirs = () if suites_dir is None else (suites_dir,)
    suite, _ = load_frozen_suite_with_digest(config, load_seed_state(config), revision, *dirs)
    splits = sorted({case.split for case in suite.cases})
    if splits != [split]:
        raise ValueError(f"{suite_ref} must hold only {split} cases, it holds {splits}")
    return dict(sorted(Counter(case_kind(config, case) for case in suite.cases).items()))


def _check_mix(
    calibration_ref: str,
    final_ref: str,
    suites_dir: Path | None,
) -> dict[str, int]:
    """Refuse two suites k cannot be carried between, and return the mix they share."""
    if calibration_ref.partition("@")[0] != final_ref.partition("@")[0]:
        raise ValueError(f"{calibration_ref} and {final_ref} are different workflows")
    calibration = _suite_mix(calibration_ref, "calibration", suites_dir)
    final = _suite_mix(final_ref, "final", suites_dir)
    if calibration != final:
        raise ValueError(
            f"k is a count, so both suites need the same cases of each kind: calibration has "
            f"{calibration}, final has {final}"
        )
    return calibration


def _loss(
    run: ControlRun,
    summary: ScoreSummary,
) -> ControlLoss:
    if summary.flag is None:
        raise ValueError(f"{run.control_id}: no flag was computed")
    return ControlLoss(
        control_id=run.control_id,
        kind=run.kind,
        adapter_revision=summary.versions.adapter_revision,
        base_sha256=summary.comparison.base_sha256,
        candidate_sha256=summary.comparison.candidate_sha256,
        lost_case_ids=summary.flag.lost_case_ids,
    )


def choose_k(
    runs: Sequence[ControlRun],
    *,
    final_suite_ref: str,
    suites_dir: Path | None = None,
) -> KChoice:
    """Work out k from the calibration controls' saved runs.

    Run it once, after the controls' labels open and before any planted candidate's
    label does (evals/DESIGN.md). The final suite is read only to count its cases.

    Args:
        runs: Every calibration control, one entry per run, including benign controls
            people labeled regressed. Those are checked like the others, left out of k, and
            listed in the result.
        final_suite_ref: The frozen final suite k will be used on, "workflow@revision".
        suites_dir: Where the frozen/ folder is. None means Sandbox's suites/; mainly
            for tests.

    Returns:
        The choice, with each control's lost cases.

    Raises:
        ValueError: If a label is missing, there are too few clean benign controls or
            unchanged reruns, a run is refused or counted twice, the runs differ in
            anything but the adapter, the suites differ in size or mix or are not
            frozen calibration and final suites, or a control lost every case.
    """
    _check_runs(runs)
    _check_enough([run for run in runs if run.label != "regressed"])
    loaded = [_load(run, suites_dir) for run in runs]
    summaries = [summary for summary, _ in loaded]
    comparisons = [comparison for _, comparison in loaded]
    _check_conditions(runs, comparisons)
    _check_distinct(runs, comparisons)
    versions = summaries[0].versions
    if not versions.suite_frozen:
        raise ValueError(f"the controls ran on {versions.suite_ref}, which is not frozen")
    mix = _check_mix(versions.suite_ref, final_suite_ref, suites_dir)
    pairs = list(zip(runs, summaries, strict=True))
    losses = tuple(_loss(run, summary) for run, summary in pairs if run.label != "regressed")
    noise = max(len(x.lost_case_ids) for x in losses if x.kind == "unchanged_control")
    benign = max(len(x.lost_case_ids) for x in losses if x.kind == "benign_control")
    k = max(noise, benign) + 1
    cases = len(summaries[0].cases)
    if k > cases:
        raise ValueError(f"a control lost all {cases} cases, so no k could flag anything")
    logger.info(f"k={k}: noise floor {noise}, most lost by a benign control {benign}")
    return KChoice(
        k=k,
        choose_k_version=CHOOSE_K_VERSION,
        flag_rule_version=FLAG_RULE_VERSION,
        signals_version=SIGNALS_VERSION,
        scorer_version=versions.scorer_version,
        calibration_suite_ref=versions.suite_ref,
        final_suite_ref=final_suite_ref,
        cases=cases,
        case_mix=mix,
        noise_floor=noise,
        most_lost_by_benign=benign,
        controls=losses,
        removed_benign=tuple(
            _loss(run, summary) for run, summary in pairs if run.label == "regressed"
        ),
    )
