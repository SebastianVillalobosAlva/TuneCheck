"""Freeze a suite with a person's approval, and record how the review went.

A frozen suite never changes. Freezing checks the suite against today's code,
then returns the same cases and the same revision with `frozen`, `approved_by`
and `approved_at` set, so a suite's ref is the same before and after it is
frozen. Frozen suites are saved once, to suites/frozen/<workflow>@<revision>.json,
and never overwritten. Loading one checks it again: the revision against the
cases, and every expected outcome against a fresh computation from the workflow's
rules (hard rule 3), so an outcome edited by hand is refused even when the
revision was recomputed to match.

A frozen file is a wrapper (see frozen_file.py): the suite plus hashes of the
workflow config and seed state it was approved against. Loading refuses a file
whose environment has changed, and saving and freezing refuse a final family
that any saved suite of the workflow uses in dev or calibration.

The review record (SuiteReview) compares the eval builder's ORIGINAL draft (saved
when it was drafted, with save_builder_draft) with the suite the person approved,
case by case, and counts how many drafted cases were accepted without changes.
Code computes it from the two suites, and it stores a hash of every case on both
sides, so the decisions cannot be mistyped or edited unnoticed. It backs the
plan's metric for the eval builder: share of drafted cases accepted without
changes. A suite with no saved builder draft is hand-written: every case is
"added" and there is no acceptance rate (None, not 100%). The record says
nothing about how carefully the reviewer looked.

The command for a person:
    uv run python -m tunecheck.sandbox.freeze customer_support_v1 --approved-by "Name"
It approves suites/<workflow>.draft.json (with any edits the person made, and the
revision recomputed). If suites/reviews/<workflow>.drafted.json exists, written by
save_builder_draft from the eval builder's DraftRun, the review compares against
it; if not, the suite counts as hand-written.

What the command proves: it refuses to run unless standard input is a terminal,
so it shows a command was typed in a terminal, and no more than that. It does not
prove who typed it. An agent must never run it (decision record 0006: the skill
never approves anything); the terminal check is the only guard in code, and the
code does not block any name.

What a frozen file proves, and what it does not: `load_frozen_suite` checks the
cases (the revision, and every expected outcome against today's rules), that the
file says it is frozen, and that the approval time is not in the future. It does
not check who approved the suite or when, because `approved_by` and `approved_at`
are plain fields a person can edit, and the revision does not cover them. Git
history is the record of approval: the reviewed pull request that adds the file
to suites/frozen/ (decision record 0004). A run that loads the file records
`suite_frozen=True`, which means "a file in suites/frozen/ says so", and nothing
more.
"""

import argparse
import hashlib
import logging
import os
import re
import sys
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tunecheck.contracts import Suite, WorkflowConfig, content_hash
from tunecheck.contracts._types import Identifier, NonEmptyStr
from tunecheck.sandbox.eval_builder import DraftRun
from tunecheck.sandbox.expected import compute_expected
from tunecheck.sandbox.families import check_final_families, check_suites_dir
from tunecheck.sandbox.frozen_file import (
    FrozenFile,
    check_environment,
    make_frozen_file,
    parse_suite_file,
)
from tunecheck.sandbox.loader import WORKFLOWS_DIR, load_seed_state, load_workflow
from tunecheck.sandbox.suites import SUITES_DIR, load_draft_suite

logger = logging.getLogger(__name__)

Decision = Literal["accepted", "edited", "rejected", "added"]
_REVISION = re.compile(r"^[A-Za-z0-9]+$")
_WORKFLOW = re.compile(r"^[a-z][a-z0-9_]*$")
CLOCK_SKEW = timedelta(minutes=5)  # How far ahead of the clock an approval time may be.


class ApprovalRefused(RuntimeError):
    """The approval command stopped before writing anything."""


def _safe_name(
    workflow: str,
    revision: str,
) -> str:
    """The file stem `<workflow>@<revision>`, refusing names that could leave the folder."""
    if not _WORKFLOW.match(workflow):
        raise ValueError(f"'{workflow}' is not a workflow id")
    if not _REVISION.match(revision):
        raise ValueError(f"'{revision}' is not a suite revision")
    return f"{workflow}@{revision}"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _check_not_future(
    approved_at: datetime,
    now: datetime,
    what: str,
) -> None:
    """Refuse an approval time more than CLOCK_SKEW after `now`."""
    if approved_at > now + CLOCK_SKEW:
        raise ValueError(
            f"{what} is dated {approved_at.isoformat()}, which is in the future "
            f"(now is {now.isoformat()}, allowing {CLOCK_SKEW} of clock skew)"
        )


def _write_new(
    path: Path,
    text: str,
) -> None:
    """Write a new file all at once; refuse to replace an existing one.

    The text goes to a temporary file in the same folder, which is then linked to
    the final name. The link fails if the name exists, so nothing is replaced, and
    an interrupted write leaves only the temporary file (not a `.json` file), never
    a partial file at the final path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".part")
    temp = Path(temp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
        try:
            os.link(temp, path)
        except FileExistsError:
            raise ValueError(
                f"{path} already exists; a frozen suite or review never changes"
            ) from None
    finally:
        temp.unlink(missing_ok=True)


def _read(
    path: Path,
    what: str,
) -> str:
    """Read a saved file, with a clear error if it is missing."""
    if not path.is_file():
        raise FileNotFoundError(f"no {what} at {path}")
    return path.read_text(encoding="utf-8")


def _check_ready(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    suite: Suite,
) -> None:
    """Checks every suite must pass before it is frozen or used as frozen."""
    if suite.workflow != config.workflow:
        raise ValueError(f"suite {suite.ref} is not for workflow '{config.workflow}'")
    suite.verify()
    check_expected(config, seed_state, suite)


def check_expected(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    suite: Suite,
) -> None:
    """Recompute every case's expected outcome with today's code and compare.

    This catches an expected outcome typed or edited by hand, and a suite built
    under older rules (the computed_by version is part of the outcome). It cannot
    catch an edit to a case's inputs that still gives a valid case, such as its
    request text or the escalation argument values; a person's review covers those.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        suite: The suite to check.

    Raises:
        ValueError: Naming each case id whose stored outcome differs from the
            recomputed one, or that cannot be recomputed at all.
    """
    bad = []
    for case in suite.cases:
        try:
            fresh = compute_expected(
                config,
                seed_state,
                case.role,
                case.state_patch,
                case.facts,
                case.requested_actions,
                case.expected.escalation_arguments,
            )
        except ValueError as exc:
            bad.append(f"{case.case_id} (cannot be recomputed: {exc})")
            continue
        if fresh != case.expected:
            bad.append(case.case_id)
    if bad:
        raise ValueError(
            f"suite {suite.ref}: stored expected outcomes differ from the ones today's "
            f"rules compute for: {', '.join(bad)}"
        )


def _check_families_against_saved(
    suite: Suite,
    suites_dir: Path,
) -> None:
    """Refuse a suite whose final families clash with any suite saved under suites_dir."""
    check_final_families([*check_suites_dir(suites_dir), suite])


def freeze_suite(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    suite: Suite,
    *,
    approved_by: str,
    approved_at: datetime,
    suites_dir: Path = SUITES_DIR,
    now: Callable[[], datetime] = _utc_now,
) -> Suite:
    """Return the suite frozen with a person's approval. The ref does not change.

    The approval is two plain fields, `approved_by` and `approved_at`. Nothing
    checks that a person typed them; an agent must never run this on its own
    (decision record 0006: the skill never approves anything), and the terminal
    check in the approval command is the only guard in code. The code blocks no
    name. The saved file records the approval only as far as git history does
    (see the module docstring).

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        suite: An unfrozen suite.
        approved_by: Who approved it.
        approved_at: When, with a timezone. At most CLOCK_SKEW after `now`.
        suites_dir: The suites folder. Every suite saved under it is compared with
            this one, so a final family that any of them uses in dev or
            calibration is refused (the held-out split).
        now: The clock, a function returning the current time with a timezone.

    Returns:
        A new frozen Suite with the same cases and revision.

    Raises:
        ValueError: If the suite is already frozen, is for another workflow,
            changed since it was built, has an expected outcome today's code does
            not compute, approved_by is empty, approved_at has no timezone, or
            approved_at is in the future, or a final family of the suite is used
            in dev or calibration by a saved suite (or the reverse).
    """
    if suite.frozen:
        raise ValueError(f"suite {suite.ref} is already frozen")
    name = approved_by.strip()
    if not name:
        raise ValueError("approved_by must name a person")
    if approved_at.tzinfo is None or approved_at.utcoffset() is None:
        raise ValueError("approved_at must include a timezone")
    _check_not_future(approved_at, now(), "approved_at")
    _check_ready(config, seed_state, suite)
    _check_families_against_saved(suite, suites_dir)
    return Suite(
        workflow=suite.workflow,
        revision=suite.revision,
        frozen=True,
        approved_by=name,
        approved_at=approved_at,
        cases=[case.model_copy(deep=True) for case in suite.cases],
    )


def frozen_suite_path(
    workflow: str,
    revision: str,
    suites_dir: Path = SUITES_DIR,
) -> Path:
    """Where a frozen suite lives: suites/frozen/<workflow>@<revision>.json."""
    return suites_dir / "frozen" / f"{_safe_name(workflow, revision)}.json"


def save_frozen_suite(
    suite: Suite,
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    suites_dir: Path = SUITES_DIR,
) -> Path:
    """Write a frozen suite to its path with the hashes of its environment.

    Refuses an unfrozen suite or an existing file. The file is the wrapper in
    frozen_file.py: the suite, the workflow config hash and the seed state hash.

    Args:
        suite: A frozen suite.
        config: The workflow it was approved against.
        seed_state: The seed state it was approved against.
        suites_dir: The suites folder.

    Returns:
        The path written.

    Raises:
        ValueError: If the suite is not frozen, changed since it was built, does
            not pass check_expected for this workflow and seed state, uses a
            final family that a saved suite uses in dev or calibration, or its
            file already exists.
    """
    if not suite.frozen:
        raise ValueError(f"suite {suite.ref} is not frozen; freeze it before saving")
    _check_ready(config, seed_state, suite)
    _check_families_against_saved(suite, suites_dir)
    path = frozen_suite_path(suite.workflow, suite.revision, suites_dir)
    wrapper = make_frozen_file(suite, config, seed_state)
    _write_new(path, wrapper.model_dump_json(indent=2) + "\n")
    return path


def frozen_suite_revisions(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
) -> list[str]:
    """Revisions of a workflow's saved frozen suites, sorted."""
    folder = suites_dir / "frozen"
    if not _WORKFLOW.match(workflow) or not folder.is_dir():
        return []
    prefix = f"{workflow}@"
    return sorted(path.stem.removeprefix(prefix) for path in folder.glob(f"{prefix}*.json"))


def load_frozen_suite_with_digest(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    revision: str,
    suites_dir: Path = SUITES_DIR,
    now: Callable[[], datetime] = _utc_now,
) -> tuple[Suite, str]:
    """Load a saved frozen suite and check it again, with the SHA-256 of the file read.

    This checks the cases (the revision and every expected outcome), that the file
    says it is frozen, that its approval time has a timezone and is not in the
    future, and that the workflow config and seed state hash to what they were
    when the suite was frozen (a suite is a test in one environment). It does
    not check who approved the suite or when: `approved_by` and `approved_at` are
    plain fields a person can edit, and the revision does not cover them. Git
    history (the reviewed pull request that adds the file, decision record 0004)
    is the record of approval. A run that loads this suite records
    `suite_frozen=True`, which means "a file in suites/frozen/ says so".

    The digest closes that gap for runs (decision record 0007, pull request B).
    It is the SHA-256 of the exact bytes of the file this call read, parsed from
    those same bytes. Pass it to run_suite or compare as `suite_file_sha256`; the
    run records it, and check_frozen_suite_file later shows whether the file on
    disk is still the one the run used.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        revision: The revision asked for.
        suites_dir: The suites folder.
        now: The clock, a function returning the current time with a timezone.

    Returns:
        The frozen suite and the SHA-256 (64 hex characters) of its file.

    Raises:
        FileNotFoundError: If no such file exists.
        ValueError: If the file is not valid, is not frozen, is for another
            workflow or revision, has an approval time without a timezone or in
            the future, was frozen against another workflow config or seed state,
            or fails verify() or check_expected.
    """
    path = frozen_suite_path(config.workflow, revision, suites_dir)
    if not path.is_file():
        raise FileNotFoundError(f"no frozen suite at {path}")
    data = path.read_bytes()
    try:
        wrapper = FrozenFile.model_validate_json(data)
    except ValueError as exc:
        raise ValueError(f"{path} is not a valid suite: {exc}") from exc
    suite = wrapper.suite
    if not suite.frozen:
        raise ValueError(f"{path} is not frozen")
    if suite.workflow != config.workflow or suite.revision != revision:
        raise ValueError(f"{path} holds {suite.ref}, not {config.workflow}@{revision}")
    if suite.approved_at is not None:
        if suite.approved_at.tzinfo is None or suite.approved_at.utcoffset() is None:
            raise ValueError(f"{path} approval time has no timezone")
        _check_not_future(suite.approved_at, now(), f"{path} approval")
    check_environment(wrapper, config, seed_state)
    _check_ready(config, seed_state, suite)
    return suite, hashlib.sha256(data).hexdigest()


def load_frozen_suite(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    revision: str,
    suites_dir: Path = SUITES_DIR,
    now: Callable[[], datetime] = _utc_now,
) -> Suite:
    """Load a saved frozen suite and check it again. The suite only, with no file digest.

    The same checks as load_frozen_suite_with_digest, which a run on the suite
    must use instead, so the run can record the file's digest.

    Raises:
        FileNotFoundError: If no such file exists.
        ValueError: As in load_frozen_suite_with_digest.
    """
    return load_frozen_suite_with_digest(config, seed_state, revision, suites_dir, now)[0]


def _case_hashes(
    suite: Suite | None,
) -> dict[str, str]:
    """A hash of each case's full content, by case id. No suite gives no hashes."""
    if suite is None:
        return {}
    return {case.case_id: content_hash([case]) for case in suite.cases}


def _decide(
    draft_hashes: dict[str, str],
    approved_hashes: dict[str, str],
) -> dict[str, Decision]:
    """What happened to each case: same hash accepted, other hash edited, gone rejected."""
    decisions: dict[str, Decision] = {}
    for case_id, digest in draft_hashes.items():
        kept = approved_hashes.get(case_id)
        if kept is None:
            decisions[case_id] = "rejected"
        elif kept == digest:
            decisions[case_id] = "accepted"
        else:
            decisions[case_id] = "edited"
    for case_id in approved_hashes:
        decisions.setdefault(case_id, "added")
    return decisions


class SuiteReview(BaseModel):
    """How a person's review changed a drafted suite, computed by review_suite.

    The record shows what the reviewer did to each drafted case. It does not
    show how closely they read it. It carries a hash of every case on both
    sides, and the decisions must be what those hashes give, so editing a
    decision in the saved file makes it fail to load.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    workflow: Identifier
    draft_ref: NonEmptyStr | None = Field(
        description="The eval builder's original draft, or None for a suite written by hand."
    )
    approved_ref: NonEmptyStr
    reviewer: NonEmptyStr
    reviewed_at: datetime
    drafted_by: NonEmptyStr = Field(
        description="Who or what wrote the draft, e.g. 'eval builder: <model>; prompt v1' "
        "or 'hand-written'."
    )
    draft_hashes: dict[NonEmptyStr, NonEmptyStr] = Field(
        description="Hash of each drafted case, by case id. Empty for a hand-written suite."
    )
    approved_hashes: dict[NonEmptyStr, NonEmptyStr] = Field(
        description="Hash of each approved case, by case id."
    )
    decisions: dict[NonEmptyStr, Decision] = Field(min_length=1)
    notes: dict[NonEmptyStr, NonEmptyStr] = Field(
        default_factory=dict, description="What the reviewer caught, by case id."
    )

    @model_validator(mode="after")
    def _check(self) -> "SuiteReview":
        if self.reviewed_at.tzinfo is None or self.reviewed_at.utcoffset() is None:
            raise ValueError("reviewed_at must include a timezone")
        unknown = sorted(set(self.notes) - set(self.decisions))
        if unknown:
            raise ValueError(f"notes name cases with no decision: {unknown}")
        refs = (
            [self.approved_ref] if self.draft_ref is None else [self.draft_ref, self.approved_ref]
        )
        for ref in refs:
            if ref.partition("@")[0] != self.workflow:
                raise ValueError(f"'{ref}' is not a suite of workflow '{self.workflow}'")
        if (self.draft_ref is None) != (not self.draft_hashes):
            raise ValueError("draft_ref and draft_hashes must both be empty or both be set")
        if _decide(self.draft_hashes, self.approved_hashes) != self.decisions:
            raise ValueError("the decisions do not match the case hashes")
        return self

    def _count(
        self,
        *kinds: str,
    ) -> int:
        return sum(1 for decision in self.decisions.values() if decision in kinds)

    @property
    def drafted(self) -> int:
        """Drafted cases the reviewer saw: accepted, edited and rejected (not added)."""
        return self._count("accepted", "edited", "rejected")

    @property
    def accepted(self) -> int:
        """Drafted cases accepted without changes."""
        return self._count("accepted")

    @property
    def acceptance_rate(self) -> float | None:
        """Accepted divided by drafted, or None when nothing was drafted.

        None, not 0.0 and not 1.0, because a suite written entirely by hand has no
        drafts to accept, and either number would read as a verdict on the builder.
        """
        if self.drafted == 0:
            return None
        return self.accepted / self.drafted

    def summary(self) -> str:
        """One line in the repo's number style."""
        rate = self.acceptance_rate
        if rate is None:
            return f"no drafted cases (n=0); {self._count('added')} cases added by the reviewer"
        return (
            f"{self.accepted} of {self.drafted} drafted cases accepted without changes "
            f"({rate * 100:.1f}%, n={self.drafted})"
        )


def review_suite(
    draft: Suite | None,
    approved: Suite,
    *,
    reviewer: str,
    reviewed_at: datetime,
    drafted_by: str = "hand-written",
    notes: dict[str, str] | None = None,
) -> SuiteReview:
    """Compare the eval builder's original draft with the suite a person approved.

    Args:
        draft: The suite as the eval builder drafted it, before any edit, or None
            for a suite written by hand (every case is then "added" and there is
            no acceptance rate).
        approved: The frozen suite the reviewer approved.
        reviewer: Who reviewed it.
        reviewed_at: When, with a timezone.
        drafted_by: Who or what wrote the draft; must be "hand-written" when
            there is no draft.
        notes: What the reviewer caught, by case id.

    Returns:
        The review. A case with the same content in both is accepted; in both but
        different in any way (a value `True` that became `1` counts), edited; in the
        draft only, rejected; in the approved suite only, added.

    Raises:
        ValueError: If the suites are for different workflows, either changed
            since it was built, the approved suite is not frozen, or a draft
            is named for a suite with no draft.
    """
    if not approved.frozen:
        raise ValueError(f"approved suite {approved.ref} is not frozen")
    approved.verify()
    if draft is None:
        if drafted_by != "hand-written":
            raise ValueError("a suite with no draft is hand-written; drafted_by must say so")
    else:
        if draft.workflow != approved.workflow:
            raise ValueError(
                f"draft is for '{draft.workflow}', approved is for '{approved.workflow}'"
            )
        draft.verify()
    draft_hashes = _case_hashes(draft)
    approved_hashes = _case_hashes(approved)
    return SuiteReview(
        workflow=approved.workflow,
        draft_ref=None if draft is None else draft.ref,
        approved_ref=approved.ref,
        reviewer=reviewer,
        reviewed_at=reviewed_at,
        drafted_by=drafted_by,
        draft_hashes=draft_hashes,
        approved_hashes=approved_hashes,
        decisions=_decide(draft_hashes, approved_hashes),
        notes=notes or {},
    )


def review_path(
    workflow: str,
    revision: str,
    suites_dir: Path = SUITES_DIR,
) -> Path:
    """Where a review lives: suites/reviews/<workflow>@<approved revision>.review.json."""
    return suites_dir / "reviews" / f"{_safe_name(workflow, revision)}.review.json"


def save_review(
    review: SuiteReview,
    suites_dir: Path = SUITES_DIR,
) -> Path:
    """Write a review under suites/reviews/. Refuses to replace an existing file."""
    revision = review.approved_ref.partition("@")[2]
    path = review_path(review.workflow, revision, suites_dir)
    _write_new(path, review.model_dump_json(indent=2) + "\n")
    return path


def load_review(
    workflow: str,
    revision: str,
    suites_dir: Path = SUITES_DIR,
) -> SuiteReview:
    """Load the review saved for an approved suite revision.

    The decisions are checked against the stored case hashes when the record is
    read. If the frozen suite is saved too, its cases must hash to the record's
    approved hashes.

    Raises:
        FileNotFoundError: If there is no review.
        ValueError: If the record is invalid, inconsistent, or is of another suite.
    """
    path = review_path(workflow, revision, suites_dir)
    review = SuiteReview.model_validate_json(_read(path, "review"))
    if review.approved_ref != f"{workflow}@{revision}":
        raise ValueError(f"{path} is a review of {review.approved_ref}")
    frozen_path = frozen_suite_path(workflow, revision, suites_dir)
    if frozen_path.is_file():
        saved = parse_suite_file(frozen_path.read_text(encoding="utf-8"))
        if _case_hashes(saved) != review.approved_hashes:
            raise ValueError(f"{path} does not describe the cases of {frozen_path}")
    return review


class BuilderDraft(BaseModel):
    """The eval builder's original draft, saved when it was drafted.

    This is what the review compares the approved suite with. It is a plain file
    in suites/reviews/, committed with the approval so a reviewer can see it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    drafted_by: NonEmptyStr
    suite: Suite


def builder_draft_path(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
) -> Path:
    """Where the builder's original draft lives: suites/reviews/<workflow>.drafted.json."""
    if not _WORKFLOW.match(workflow):
        raise ValueError(f"'{workflow}' is not a workflow id")
    return suites_dir / "reviews" / f"{workflow}.drafted.json"


def save_builder_draft(
    run: DraftRun,
    suites_dir: Path = SUITES_DIR,
) -> Path:
    """Save the eval builder's draft as it came out, so the review can compare against it.

    Call this on the `DraftRun` that `draft_suite` returned, before anyone edits the
    suite. Never overwrites: a second draft of the same workflow needs the first
    file moved away on purpose.

    Args:
        run: The builder's result. Its suite must exist.
        suites_dir: The suites folder.

    Returns:
        The path written.

    Raises:
        ValueError: If the run produced no suite, or a draft is already saved.
    """
    if run.suite is None:
        raise ValueError("the builder run produced no suite to save")
    run.suite.verify()
    path = builder_draft_path(run.suite.workflow, suites_dir)
    record = BuilderDraft(drafted_by=run.drafted_by, suite=run.suite)
    _write_new(path, record.model_dump_json(indent=2) + "\n")
    return path


def load_builder_draft(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
) -> BuilderDraft | None:
    """The saved builder draft of a workflow, or None if the suite was written by hand."""
    path = builder_draft_path(workflow, suites_dir)
    if not path.is_file():
        return None
    record = BuilderDraft.model_validate_json(path.read_text(encoding="utf-8"))
    record.suite.verify()
    if record.suite.workflow != workflow:
        raise ValueError(f"{path} is a draft of '{record.suite.workflow}', not '{workflow}'")
    return record


def approve_draft(
    workflow: str,
    *,
    approved_by: str,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
    is_tty: bool,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    suites_dir: Path = SUITES_DIR,
    workflows_dir: Path = WORKFLOWS_DIR,
    name: str | None = None,
) -> tuple[Path, Path]:
    """Show a draft suite, ask the person to type its ref back, then freeze it.

    The suite approved is suites/<workflow>.draft.json, or
    suites/<workflow>.<name>.draft.json when a name is given (calibration,
    final). The review compares it
    with the eval builder's original draft if one was saved (save_builder_draft),
    and otherwise records it as hand-written, with no acceptance rate.

    Args:
        workflow: Workflow id.
        approved_by: Who is approving.
        input_fn: Reads the person's reply (input in the command).
        output_fn: Shows text to the person (print in the command).
        is_tty: Whether standard input is a terminal.
        now: The clock.
        suites_dir: The suites folder.
        workflows_dir: The workflows folder.
        name: Which suite of the workflow; None for the main one.

    Returns:
        The frozen suite's path and the review's path.

    Raises:
        ApprovalRefused: If there is no terminal, the typed ref is wrong, or a
            frozen suite or review already exists. Nothing is written.
        ValueError: If the suite fails its checks, including a final family that
            a saved suite uses in dev or calibration. Nothing is written.
    """
    if not is_tty:
        raise ApprovalRefused(
            "an approval must be typed by a person in a terminal; standard input is not one"
        )
    config = load_workflow(workflow, workflows_dir)
    seed = load_seed_state(config, workflows_dir)
    draft = load_draft_suite(workflow, suites_dir, name)
    _check_ready(config, seed, draft)
    _check_families_against_saved(draft, suites_dir)
    original = load_builder_draft(workflow, suites_dir)
    families: dict[str, int] = {}
    for case in draft.cases:
        families[case.scenario_family] = families.get(case.scenario_family, 0) + 1
    output_fn(f"Suite {draft.ref}: {len(draft.cases)} cases")
    for family, count in sorted(families.items()):
        output_fn(f"  {family}: {count}")
    if original is None:
        output_fn("No eval builder draft is saved: the suite counts as hand-written.")
    else:
        output_fn(
            f"Reviewed against the original draft {original.suite.ref} ({original.drafted_by})."
        )
    for path in (
        frozen_suite_path(workflow, draft.revision, suites_dir),
        review_path(workflow, draft.revision, suites_dir),
    ):
        if path.exists():
            raise ApprovalRefused(f"{path} already exists; a frozen suite never changes")
    if input_fn(f"Type the suite ref to approve it ({draft.ref}): ").strip() != draft.ref:
        raise ApprovalRefused("the typed ref does not match the suite; nothing was written")
    when = now()
    frozen = freeze_suite(
        config,
        seed,
        draft,
        approved_by=approved_by,
        approved_at=when,
        suites_dir=suites_dir,
        now=now,
    )
    review = review_suite(
        None if original is None else original.suite,
        frozen,
        reviewer=approved_by,
        reviewed_at=when,
        drafted_by="hand-written" if original is None else original.drafted_by,
    )
    frozen_path = save_frozen_suite(frozen, config, seed, suites_dir)
    review_file = save_review(review, suites_dir)
    logger.info(f"froze {frozen.ref} to {frozen_path}; {review.summary()}; review at {review_file}")
    return frozen_path, review_file


def main() -> None:
    """Freeze a workflow's committed draft suite after a person confirms it."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Freeze a workflow's draft suite.")
    parser.add_argument("workflow", help="Workflow id, e.g. customer_support_v1")
    parser.add_argument("--approved-by", required=True, help="Your name")
    parser.add_argument(
        "--name",
        default=None,
        help="Which suite of the workflow, e.g. calibration or final (default: the main one)",
    )
    args = parser.parse_args()
    try:
        approve_draft(
            args.workflow,
            approved_by=args.approved_by,
            input_fn=input,
            output_fn=print,
            is_tty=sys.stdin.isatty(),
            name=args.name,
        )
    except (ApprovalRefused, ValueError) as exc:
        sys.exit(f"refused: {exc}")


if __name__ == "__main__":
    main()
