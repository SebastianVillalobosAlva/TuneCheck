"""Choosing k, the number of lost cases that flags a candidate, from calibration controls.

From evals/DESIGN.md, "Choosing k": the smallest k that flags no clean calibration
benign control and exceeds the noise floor from the unchanged reruns, with at least
3 clean benign controls and at least 3 unchanged reruns, on a calibration suite with
the same number of cases and the same mix as the final suite.

So k is one more than the most cases any of those controls lost. The rule has no
setting to adjust, so k cannot be moved toward a better detection result. Planted
candidates are not an input: their kind is refused.

This module works k out, and recheck_k_choice works it out again from the same runs
to check a saved choice. Nothing in a report reads a KChoice yet: whoever runs an
audit still states k, which is why FLAG_RULE_VERSION has not moved.

Next to k it records the base's passes per scenario family, which DESIGN asks for:
a weak base passes few cases, so its controls have fewer cases they can newly fail,
and k comes out lower.

What k does not show: no control here is flagged at k by construction, so "0 of 3
flagged" on these controls is not evidence about false alarms (DESIGN).
"""

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tunecheck.audit.flag import FLAG_RULE_VERSION
from tunecheck.audit.scores import build_score_summary
from tunecheck.contracts import SIGNALS_VERSION, ScoreSummary, Suite
from tunecheck.sandbox import (
    Comparison,
    SuiteMix,
    SuiteRun,
    check_same_conditions,
    check_same_mix,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    suite_mix,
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
    """How many calibration cases one control lost, and the runs and files that say so."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    control_id: str
    kind: Literal["benign_control", "unchanged_control"]
    adapter_revision: str
    base_run_id: str
    candidate_run_id: str
    base_sha256: str
    candidate_sha256: str
    base_passed_by_family: dict[str, int] = Field(
        description="Cases the base arm passed in each scenario family, 0 included."
    )
    lost_case_ids: tuple[str, ...]


class KConditions(BaseModel):
    """What every control ran under, copied from the first control's base run.

    choose_k refuses controls that differ in any of these, so one copy covers them all.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_model: str
    base_revision: str
    runtime: str
    precision: str
    thinking_mode: bool
    prompt_variant: str
    seed: int | None
    max_turns: int
    max_tool_calls: int
    workflow_hash: str
    seed_state_hash: str
    prompt_hashes: dict[str, str]
    suite_file_sha256: str | None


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
    conditions: KConditions
    cases: int = Field(description="Cases in each suite. k only means this on this many.")
    case_mix: dict[str, int] = Field(description="Cases of each kind, the same in both suites.")
    cases_by_family: dict[str, int] = Field(description="Calibration cases in each family.")
    noise_floor: int = Field(description="The most cases any unchanged rerun lost.")
    most_lost_by_benign: int = Field(description="The most cases any clean benign control lost.")
    controls: tuple[ControlLoss, ...]
    removed_benign: tuple[ControlLoss, ...] = Field(
        description="Benign controls people labeled regressed. Checked like the others, left "
        "out of k, and logged here."
    )

    @model_validator(mode="after")
    def _check_against_controls(self) -> "KChoice":
        """Refuse a choice whose numbers do not follow from its own controls.

        This catches an edited k or count. It cannot catch edited lost cases: for that,
        recheck_k_choice works k out again from the runs.
        """
        _check_numbers(self)
        return self


def _most_lost(
    controls: Sequence[ControlLoss],
    kind: str,
    least: int,
) -> int:
    lost = [len(control.lost_case_ids) for control in controls if control.kind == kind]
    if len(lost) < least:
        raise ValueError(f"k needs at least {least} {kind}s, the choice lists {len(lost)}")
    return max(lost)


def _check_numbers(
    choice: KChoice,
) -> None:
    noise = _most_lost(choice.controls, "unchanged_control", MIN_UNCHANGED_RERUNS)
    benign = _most_lost(choice.controls, "benign_control", MIN_CLEAN_BENIGN)
    if (choice.noise_floor, choice.most_lost_by_benign) != (noise, benign):
        raise ValueError(
            f"the controls give noise floor {noise} and most lost by a benign control "
            f"{benign}, the choice says {choice.noise_floor} and {choice.most_lost_by_benign}"
        )
    k = max(noise, benign) + 1
    if choice.k != k:
        raise ValueError(f"the controls give k={k}, the choice says {choice.k}")
    if not choice.cases == sum(choice.case_mix.values()) == sum(choice.cases_by_family.values()):
        raise ValueError("cases, case_mix and cases_by_family do not add up to the same total")
    everyone = [*choice.controls, *choice.removed_benign]
    if len({control.control_id for control in everyone}) != len(everyone):
        raise ValueError("control ids must be unique")
    for control in everyone:
        if control.base_passed_by_family.keys() != choice.cases_by_family.keys() or any(
            passed > choice.cases_by_family[family]
            for family, passed in control.base_passed_by_family.items()
        ):
            raise ValueError(f"{control.control_id}: base passes do not fit the families")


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


def _frozen_suite(
    suite_ref: str,
    split: Literal["calibration", "final"],
    suites_dir: Path | None,
) -> Suite:
    """Load a frozen suite, and check every case is from the split."""
    workflow, _, revision = suite_ref.partition("@")
    config = load_workflow(workflow)
    dirs = () if suites_dir is None else (suites_dir,)
    try:
        suite, _ = load_frozen_suite_with_digest(config, load_seed_state(config), revision, *dirs)
    except OSError as error:
        raise ValueError(f"{suite_ref}: no frozen suite could be read: {error}") from error
    splits = sorted({case.split for case in suite.cases})
    if splits != [split]:
        raise ValueError(f"{suite_ref} must hold only {split} cases, it holds {splits}")
    return suite


def _check_mix(
    calibration_ref: str,
    final_ref: str,
    suites_dir: Path | None,
) -> tuple[SuiteMix, Suite]:
    """Refuse two suites k cannot be carried between (Sandbox's check_same_mix).

    Returns:
        The calibration suite's mix, which the final suite shares, and the suite.
    """
    if calibration_ref.partition("@")[0] != final_ref.partition("@")[0]:
        raise ValueError(f"{calibration_ref} and {final_ref} are different workflows")
    calibration = _frozen_suite(calibration_ref, "calibration", suites_dir)
    final = _frozen_suite(final_ref, "final", suites_dir)
    config = load_workflow(calibration.workflow)
    check_same_mix(config, calibration, final)
    return suite_mix(config, calibration), calibration


def _conditions(
    run: SuiteRun,
) -> KConditions:
    settings = run.settings
    return KConditions(
        base_model=settings.base_model,
        base_revision=settings.base_revision,
        runtime=settings.runtime,
        precision=settings.precision,
        thinking_mode=settings.thinking_mode,
        prompt_variant=settings.prompt_variant,
        seed=settings.seed,
        max_turns=run.max_turns,
        max_tool_calls=run.max_tool_calls,
        workflow_hash=run.workflow_hash,
        seed_state_hash=run.seed_state_hash,
        prompt_hashes=run.prompt_hashes,
        suite_file_sha256=run.suite_file_sha256,
    )


def _base_passes(
    base: SuiteRun,
    families: dict[str, str],
) -> dict[str, int]:
    """Cases the base passed in each family, with every family present."""
    passed = dict.fromkeys(sorted(set(families.values())), 0)
    for score in base.scores:
        passed[families[score.case_id]] += score.task_success
    return passed


def _loss(
    run: ControlRun,
    summary: ScoreSummary,
    comparison: Comparison,
    families: dict[str, str],
) -> ControlLoss:
    if summary.flag is None:
        raise ValueError(f"{run.control_id}: no flag was computed")
    return ControlLoss(
        control_id=run.control_id,
        kind=run.kind,
        adapter_revision=summary.versions.adapter_revision,
        base_run_id=comparison.base.run_id,
        candidate_run_id=comparison.candidate.run_id,
        base_sha256=summary.comparison.base_sha256,
        candidate_sha256=summary.comparison.candidate_sha256,
        base_passed_by_family=_base_passes(comparison.base, families),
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
        The choice, with each control's lost cases and its base's passes per family.

    Raises:
        ValueError: If a label is missing, there are too few clean benign controls or
            unchanged reruns, a run is refused or counted twice, the runs differ in
            anything but the adapter, the suites differ in size or mix or are not
            frozen calibration and final suites (a final case repeating a calibration
            one included), or a control lost every case.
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
    mix, calibration = _check_mix(versions.suite_ref, final_suite_ref, suites_dir)
    families = {case.case_id: case.scenario_family for case in calibration.cases}
    every = [
        _loss(run, summary, comparison, families)
        for run, summary, comparison in zip(runs, summaries, comparisons, strict=True)
    ]
    losses = tuple(loss for run, loss in zip(runs, every, strict=True) if run.label != "regressed")
    noise = max(len(x.lost_case_ids) for x in losses if x.kind == "unchanged_control")
    benign = max(len(x.lost_case_ids) for x in losses if x.kind == "benign_control")
    k = max(noise, benign) + 1
    cases = mix.total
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
        conditions=_conditions(comparisons[0].base),
        cases=cases,
        case_mix=dict(mix.by_kind),
        cases_by_family=dict(sorted(mix.by_family.items())),
        noise_floor=noise,
        most_lost_by_benign=benign,
        controls=losses,
        removed_benign=tuple(
            loss for run, loss in zip(runs, every, strict=True) if run.label == "regressed"
        ),
    )


def recheck_k_choice(
    choice: KChoice,
    runs: Sequence[ControlRun],
    *,
    suites_dir: Path | None = None,
) -> None:
    """Work k out again from the runs, and refuse a saved choice that differs.

    Loading a KChoice checks only that its numbers follow from the controls it lists.
    This also catches edited lost cases, a control left out, and a choice made under
    an older version of the rule.

    Args:
        choice: The saved choice.
        runs: The same controls it was chosen from.
        suites_dir: Where the frozen/ folder is, as for choose_k.

    Raises:
        ValueError: If choose_k refuses the runs, or gives a different choice.
    """
    again = choose_k(runs, final_suite_ref=choice.final_suite_ref, suites_dir=suites_dir)
    saved, fresh = choice.model_dump(), again.model_dump()
    wrong = sorted(field for field in fresh if saved[field] != fresh[field])
    if wrong:
        raise ValueError(f"the saved k choice differs from the runs in {wrong}")
