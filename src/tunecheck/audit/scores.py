"""Build the code half of a Report (ScoreSummary) from a comparison saved on disk.

Everything here is copied or computed from ScoreRecords and the run's recorded
conditions, never by an LLM (hard rule 2). The metric table and the flag's
signals live in the Report contract; this module only fills them in. The
auditor gets the result to explain and has no way to change it (hard rule 4).

The summary is built from a run folder, not from a Comparison in memory: the
saved files are read once, checked against this code with Sandbox's
load_comparison, and hashed, so the scores and the digests in the report are of
the same bytes, and an edited or unchecked comparison cannot be reported.
"""

import hashlib
from pathlib import Path
from typing import Any, Literal

from tunecheck.audit.baseline_prompt import check_well_prompted_run, register_well_prompted
from tunecheck.audit.flag import compute_flag
from tunecheck.contracts import (
    METRICS,
    METRICS_VERSION,
    CaseResult,
    ComparisonRef,
    MetricComparison,
    ReportVersions,
    ScoreSummary,
    Suite,
    WorkflowConfig,
    metric_value,
)
from tunecheck.sandbox import (
    Comparison,
    SuiteRun,
    check_expected,
    check_same_conditions,
    load_comparison,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_run,
    load_seed_state,
    load_workflow,
    read_run_checks,
)

# Bump when what this module copies into a ScoreSummary changes.
# 7: an optional well-prompted base run, checked and copied into the third arm.
SCORES_VERSION = "8"
METRICS_COMPUTED_BY = f"tunecheck.audit.scores@{SCORES_VERSION}"

# An "unsealed" report is rebuilt from a sealed one when labels lock
# (Report.check_unsealed), never written from a run folder, so it is not offered here.
CandidateSource = Literal["trained", "imported", "sealed"]

# The files compare(out_dir=...) writes, one per arm.
_ARM_FILES = {"base": "base.json", "candidate": "candidate.json"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_digests(
    run_dir: Path,
) -> dict[str, str]:
    """SHA-256 of each arm's saved run in a comparison folder, keyed by arm."""
    return {arm: _sha256((run_dir / name).read_bytes()) for arm, name in _ARM_FILES.items()}


def _is_hand_written_draft(
    suite_ref: str,
) -> bool:
    """Whether a draft suite_ref is its workflow's hand-written draft.

    _run_suite reads a run on a draft against the hand-written draft unless it is given
    another one, so any other ref on a draft is a draft someone else wrote, such as the
    eval builder's. A workflow with no hand-written draft has none to match.
    """
    workflow = suite_ref.split("@", 1)[0]
    try:
        return load_draft_suite(workflow).ref == suite_ref
    except FileNotFoundError:
        return False


def _run_suite(
    run: SuiteRun,
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    suites_dir: Path | None,
    draft_suite: Suite | None,
) -> Suite:
    """The suite a saved run used: its draft, or the frozen file it recorded reading.

    A run on a draft uses draft_suite when given (such as the eval builder's draft),
    else the workflow's hand-written draft. Either draft must be the run's suite_ref,
    and its expected outcomes must be the ones code computes today (hard rule 3).

    Raises:
        ValueError: If the frozen suite file is not the one the run read, or
            a draft_suite is given for a run on a frozen suite, the run's draft is
            not the one given (or, with none given, not the hand-written one), the
            draft changed since it was built, or its expected outcomes are not the
            ones code computes.
    """
    if not run.suite_frozen:
        suite = load_draft_suite(run.workflow) if draft_suite is None else draft_suite
        if suite.ref != run.suite_ref:
            hint = " (pass the run's own draft as draft_suite)" if draft_suite is None else ""
            raise ValueError(f"the run used {run.suite_ref}, not the draft {suite.ref}{hint}")
        # Checked here, not only in load_comparison, so an edited draft is named as edited
        # rather than failing check_expected below with a less direct message.
        suite.verify()
        check_expected(config, seed_state, suite)
        return suite
    if draft_suite is not None:
        # Needed: a frozen Suite passed in memory would skip the frozen file's digest check
        # below, and load_comparison takes suite_file_sha256 from the run itself.
        raise ValueError(
            f"the run used the frozen suite {run.suite_ref}; a draft suite is only for "
            "a run on a draft"
        )
    revision = run.suite_ref.split("@", 1)[1]
    dirs = () if suites_dir is None else (suites_dir,)
    suite, digest = load_frozen_suite_with_digest(config, seed_state, revision, *dirs)
    if digest != run.suite_file_sha256:
        raise ValueError(f"the frozen suite file for {run.suite_ref} is not the one the run read")
    return suite


def _load_checked(
    run_dir: Path,
    suites_dir: Path | None = None,
    draft_suite: Suite | None = None,
) -> tuple[Comparison, dict[str, str], Suite]:
    """Load a saved comparison, checked against this code, with digests of the bytes loaded.

    A run on a draft suite is checked against draft_suite when given, else the
    workflow's hand-written draft. A run on a frozen suite is checked against the
    frozen file, which must be the exact file the run recorded reading
    (suite_file_sha256).

    Raises:
        FileNotFoundError: If the folder lacks base.json or candidate.json.
        ValueError: If Sandbox refuses the runs, a file changed while loading, the
            frozen suite file is not the one the run read, or
            a draft_suite is given for a run on a frozen suite, the run's draft is
            not the one given (or, with none given, not the hand-written one), the
            draft changed since it was built, or its expected outcomes are not the
            ones code computes.
    """
    saved = {arm: (run_dir / name).read_bytes() for arm, name in _ARM_FILES.items()}
    base_run = SuiteRun.model_validate_json(saved["base"])
    config = load_workflow(base_run.workflow)
    seed_state = load_seed_state(config)
    suite = _run_suite(base_run, config, seed_state, suites_dir, draft_suite)
    comparison = load_comparison(run_dir, config, suite, seed_state)
    for arm, data in saved.items():
        if SuiteRun.model_validate_json(data) != getattr(comparison, arm):
            raise ValueError(f"{run_dir / _ARM_FILES[arm]} changed while it was being loaded")
    return comparison, {arm: _sha256(data) for arm, data in saved.items()}, suite


def _load_well_prompted(
    path: Path,
    comparison: Comparison,
    suite: Suite,
) -> tuple[SuiteRun, str]:
    """Load the well-prompted base run, checked against the comparison, with its digest.

    The run is saved apart from the comparison folder, so nothing else checks it.
    It must be the base arm on the well-prompted prompt, under the scorer and
    expected-outcome versions the prompt was written for, and recorded under the
    same conditions as the candidate in everything but its prompt (hard rule 5):
    the same cases, suite file, runtime, precision, seed and starting state. A
    run check (such as serving-check.json) in the run's folder must have passed,
    as load_comparison requires for the other two arms. A folder with no check
    file passes, so this catches a failed check but does not prove serving.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a run check in its folder did not pass, the prompt cannot
            be registered for this suite, Sandbox refuses the run, the file
            changed while loading, the run is not the well-prompted base arm, or
            its conditions differ from the candidate's.
    """
    checks = read_run_checks(path.parent)
    refused = {name: status for name, status in checks.items() if status != "passed"}
    if refused:
        raise ValueError(
            f"well-prompted run {path}: run checks in its folder did not pass: {refused}"
        )
    data = path.read_bytes()
    config = load_workflow(comparison.candidate.workflow)
    seed_state = load_seed_state(config)
    register_well_prompted(suite)
    third = load_run(path, config, suite, seed_state)
    if SuiteRun.model_validate_json(data) != third:
        raise ValueError(f"{path} changed while it was being loaded")
    check_well_prompted_run(third)
    try:
        check_same_conditions(third, comparison.candidate, allow_prompt_difference=True)
    except ValueError as error:
        # Sandbox calls the two runs "base and candidate"; here "base" is this file.
        raise ValueError(
            f"well-prompted run {path} does not match the candidate's conditions: {error}"
        ) from error
    return third, _sha256(data)


def _versions(
    comparison: Comparison,
    candidate_source: CandidateSource,
    dataset_revision: str | None,
    sealed_mapping_sha256: str | None,
    third: SuiteRun | None,
) -> ReportVersions:
    """Copy the conditions every arm ran under from the comparison, and the third arm's prompt."""
    base, settings = comparison.base, comparison.candidate.settings
    return ReportVersions(
        base_model=settings.base_model,
        candidate_source=candidate_source,
        adapter_revision=settings.adapter_revision,
        dataset_revision=dataset_revision,
        sealed_mapping_sha256=sealed_mapping_sha256,
        suite_ref=base.suite_ref,
        suite_frozen=base.suite_frozen,
        case_ids=base.case_ids,
        workflow_hash=base.workflow_hash,
        seed_state_hash=base.seed_state_hash,
        scorer_version=base.scorer_version,
        expected_versions=base.expected_versions,
        prompt_variant=settings.prompt_variant,
        well_prompted_prompt_variant=None if third is None else third.settings.prompt_variant,
        prompt_hashes=base.prompt_hashes,
        well_prompted_prompt_hashes=None if third is None else dict(third.prompt_hashes),
        max_turns=base.max_turns,
        max_tool_calls=base.max_tool_calls,
        config_revision=None,
        runtime=settings.runtime,
        precision=settings.precision,
        thinking_mode=settings.thinking_mode,
        seed=settings.seed,
    )


def build_score_summary(
    run_dir: Path,
    *,
    candidate_source: CandidateSource,
    dataset_revision: str | None,
    sealed_mapping_sha256: str | None,
    k: int | None = None,
    suites_dir: Path | None = None,
    draft_suite: Suite | None = None,
    well_prompted_run: Path | None = None,
) -> tuple[ScoreSummary, Comparison]:
    """Load one saved comparison and copy it into a ScoreSummary.

    Args:
        run_dir: The folder compare(out_dir=...) wrote, holding base.json and
            candidate.json. The workflow is read from the runs.
        candidate_source: "trained", "imported", or "sealed" (every evaluation
            candidate). Sandbox does not record it, so the caller states it.
        dataset_revision: The training data revision for a trained candidate;
            None for an imported or sealed one.
        sealed_mapping_sha256: SHA-256 of the sealed mapping file, for a sealed
            candidate; None otherwise. A sealed candidate's adapter_revision must
            be a bundle digest or a Hub commit, since it is the key into that file.
        k: Lost cases needed to flag the candidate. None builds no flag, which the
            contract refuses for a frozen suite.
        suites_dir: Where a frozen suite's frozen/ folder is. None means
            Sandbox's suites/; mainly for tests.
        draft_suite: For a run on a draft suite that is not the workflow's
            hand-written draft, such as the eval builder's: the suite it used. It
            must be the run's suite_ref. None means the hand-written draft.
        well_prompted_run: The file save_run wrote for the base model on the
            well-prompted prompt, the third arm. It is registered, loaded and
            checked against the candidate's conditions before its records,
            metrics, digest, path, run id and prompt hashes go into the summary.
            None means the arm was not run. It does not change the deltas or the
            flag, which compare the candidate with the base.

    Returns:
        The ScoreSummary, with one CaseResult per case, failed episodes included,
        and the flag when k is given; and the checked comparison (two arms; the
        third arm's episodes are not in it).

    Raises:
        FileNotFoundError: If the folder lacks a run.
        ValueError: If Sandbox refuses the runs, a file changed while loading, k is
            not a whole number from 1 to the number of cases, or
            a draft_suite is given for a run on a frozen suite, the run's draft is
            not the one given (or, with none given, not the hand-written one), the
            draft changed since it was built, or its expected outcomes are not the
            ones code computes. With well_prompted_run, also if that run is refused
            (see _load_well_prompted).
    """
    comparison, digests, suite = _load_checked(run_dir, suites_dir, draft_suite)
    third, third_sha256 = None, None
    if well_prompted_run is not None:
        # Resolved, so the report names a file a reader can find from any folder.
        well_prompted_run = well_prompted_run.resolve()
        third, third_sha256 = _load_well_prompted(well_prompted_run, comparison, suite)
    pairs = comparison.pairs()
    # check_same_conditions proved the same case ids in the same order, so pair by position.
    third_scores = [None] * len(pairs) if third is None else third.scores
    base_scores, candidate_scores = comparison.base.scores, comparison.candidate.scores
    metrics = []
    for name in METRICS:
        base = metric_value(name, base_scores)
        candidate = metric_value(name, candidate_scores)
        metrics.append(
            MetricComparison(
                metric=name,
                base=base,
                candidate=candidate,
                well_prompted_base=None if third is None else metric_value(name, third.scores),
                delta=candidate - base,
            )
        )
    cases = tuple(
        CaseResult(case_id=case_id, base=base, candidate=candidate, well_prompted_base=wp)
        for (case_id, base, candidate), wp in zip(pairs, third_scores, strict=True)
    )
    summary = ScoreSummary(
        versions=_versions(
            comparison, candidate_source, dataset_revision, sealed_mapping_sha256, third
        ),
        comparison=ComparisonRef(
            path=str(run_dir),
            base_sha256=digests["base"],
            candidate_sha256=digests["candidate"],
            well_prompted_base_sha256=third_sha256,
            well_prompted_base_path=None if third is None else str(well_prompted_run),
            well_prompted_base_run_id=None if third is None else third.run_id,
        ),
        metrics_computed_by=METRICS_COMPUTED_BY,
        metrics_version=METRICS_VERSION,
        cases=cases,
        metrics=tuple(metrics),
        flag=None if k is None else compute_flag(cases, k, case_ids=comparison.base.case_ids),
    )
    return summary, comparison


def recording_gaps(
    summary: ScoreSummary,
) -> tuple[str, ...]:
    """What the report cannot tell, stated so it is not misread.

    Its text goes into every report's untested list: when it changes, bump
    FAKE_AUDITOR_MODEL in tunecheck.audit.run_record and AUDITOR_PROMPT_VERSION
    in tunecheck.audit.auditor.

    Args:
        summary: The code-built scores for one comparison.

    Returns:
        One plain sentence per gap, for the report's untested list.
    """
    versions = summary.versions
    gaps = [
        f"The candidate source ({versions.candidate_source}), dataset revision and sealed mapping "
        "digest were stated by whoever ran the audit; the runs do not record them, so they are "
        "not checked.",
        "Decoding settings other than the seed (temperature, top-p) are not recorded.",
    ]
    if summary.flag is None:
        gaps.append("No k was given, so the report does not say whether to flag.")
    else:
        gaps.append(
            f"k={summary.flag.k} was stated by whoever ran the audit; it was not chosen "
            "from calibration controls."
        )
    if versions.seed is None:
        gaps.append("No sampling seed was set, so a rerun may not give the same episodes.")
    if not summary.has_well_prompted_base:
        gaps.append(
            "The well-prompted base model was not run, so the report cannot say whether "
            "a better prompt alone would have done as well as fine-tuning."
        )
    else:
        gaps.append(
            "The well-prompted base model's prompt restates the rules the scorer and the "
            "expected outcomes check, so it shows what the base model does when it is told "
            "them. The comparison is fair only if the candidate was trained on data that "
            "follows the same rules, as the regression plan's replay check requires (every "
            "training conversation is replayed and scored before it counts); the report "
            "does not check how the candidate was trained."
        )
        # Only a report with the third arm gets the next two lines, and none could be built
        # before audit.scores@7, so they need no FAKE_AUDITOR_MODEL or AUDITOR_PROMPT_VERSION
        # bump: bumping FAKE_AUDITOR_MODEL would make every saved fallback record unloadable.
        gaps.append(
            "The well-prompted wording was tuned against the development cases and was not "
            "piloted on them before its prompt hash was frozen, so its numbers mean most on "
            "held-out families; this report does not check which split its cases come from."
        )
        gaps.append(
            "The well-prompted run's serving was not checked the way the comparison's was: "
            "only a failed run check file next to it is refused."
        )
    if versions.config_revision is None:
        gaps.append("Platform's RunConfig does not exist yet, so config_revision is empty.")
    if not versions.suite_frozen:
        gaps.append(f"The suite {versions.suite_ref} is a draft, not frozen.")
        # Added at audit.scores@8. No saved report or auditor record is on a draft other
        # than the hand-written one, so, as for the third arm's lines, FAKE_AUDITOR_MODEL
        # and AUDITOR_PROMPT_VERSION stay: bumping the first would make every saved
        # fallback record unloadable.
        if not _is_hand_written_draft(versions.suite_ref):
            gaps.append(
                "The suite is not the workflow's hand-written draft, so its cases were "
                "written elsewhere, such as by the eval builder's model at EVAL_DRAFT. Code "
                "computed its expected outcomes; the report does not check who wrote the "
                "cases or whether a person reviewed them."
            )
    return tuple(gaps)
