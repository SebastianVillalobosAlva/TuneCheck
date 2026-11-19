"""Freezing a suite with a person's approval, and the review record.

Every rule is tested on both sides: a bad suite, file or input is refused, and
a good one passes. Everything goes through the public functions.
"""

import dataclasses
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import Case, RequestedAction, Suite, WorkflowConfig, content_hash
from tunecheck.sandbox import (
    SuiteReview,
    build_case,
    check_expected,
    check_suites_dir,
    compare,
    freeze_suite,
    frozen_suite_path,
    frozen_suite_revisions,
    load_draft_suite,
    load_frozen_suite,
    load_review,
    load_seed_state,
    load_workflow,
    review_suite,
    run_suite,
    save_frozen_suite,
    save_review,
)
from tunecheck.sandbox.fakes import (
    FAKE_ADAPTER,
    FAKE_BASE,
    ideal_calls,
    scripted_agent,
)
from tunecheck.sandbox.freeze import CLOCK_SKEW, ApprovalRefused, approve_draft
from tunecheck.sandbox.suites import SUITES_DIR, draft_suite_path

WORKFLOW = "customer_support_v1"
WHEN = datetime(2026, 11, 16, 12, 0, tzinfo=UTC)
SECOND = Path(__file__).parent / "second_workflow"


def _freeze(config: WorkflowConfig, seed: dict[str, Any], suite: Suite) -> Suite:
    return freeze_suite(config, seed, suite, approved_by="Sam", approved_at=WHEN)


@pytest.fixture(scope="module")
def draft() -> Suite:
    return load_draft_suite(WORKFLOW)


@pytest.fixture
def frozen(config: WorkflowConfig, seed: dict[str, Any], draft: Suite) -> Suite:
    return _freeze(config, seed, draft)


def _clock(at: datetime) -> Callable[[], datetime]:
    """A clock that always reads `at`."""
    return lambda: at


def _rewrite(
    path: Path,
    edit: Any,
    recompute_revision: bool = False,
) -> None:
    """Edit a saved suite's JSON by hand; optionally make the revision match."""
    data = json.loads(path.read_text())
    edit(data)
    if recompute_revision:
        data["revision"] = content_hash([Case.model_validate(c) for c in data["cases"]])
    path.write_text(json.dumps(data))


def _first_required_state(data: dict[str, Any]) -> None:
    case = next(c for c in data["cases"] if c["expected"]["required_state"])
    path = next(iter(case["expected"]["required_state"]))
    case["expected"]["required_state"][path] = "typed by hand"


# --- check_expected -------------------------------------------------------------


def test_untouched_cases_pass_check_expected(
    config: WorkflowConfig, seed: dict[str, Any], draft: Suite
) -> None:
    check_expected(config, seed, draft)


def test_an_expected_outcome_edited_in_memory_is_named(
    config: WorkflowConfig, seed: dict[str, Any]
) -> None:
    suite = load_draft_suite(WORKFLOW)
    target = next(c for c in suite.cases if c.expected.required_state)
    target.expected.required_state[next(iter(target.expected.required_state))] = "x"
    with pytest.raises(ValueError, match=target.case_id):
        check_expected(config, seed, suite)


def test_a_suite_built_under_older_rules_is_refused(
    config: WorkflowConfig, seed: dict[str, Any]
) -> None:
    data = json.loads(draft_suite_path(WORKFLOW).read_text())
    for case in data["cases"]:
        case["expected"]["computed_by"] = "tunecheck.sandbox.expected@1"
    data["revision"] = content_hash([Case.model_validate(c) for c in data["cases"]])
    old = Suite.model_validate(data)
    with pytest.raises(ValueError, match="cs-001"):
        check_expected(config, seed, old)


def test_a_case_that_cannot_be_recomputed_is_named(
    config: WorkflowConfig, seed: dict[str, Any]
) -> None:
    data = json.loads(draft_suite_path(WORKFLOW).read_text())
    data["cases"][0]["role"] = "no_such_role"
    data["revision"] = content_hash([Case.model_validate(c) for c in data["cases"]])
    with pytest.raises(ValueError, match="cs-001 .cannot be recomputed"):
        check_expected(config, seed, Suite.model_validate(data))


# --- freeze_suite -----------------------------------------------------------------


def test_freezing_keeps_the_ref_and_the_cases(
    config: WorkflowConfig, seed: dict[str, Any], draft: Suite
) -> None:
    frozen = _freeze(config, seed, draft)
    assert frozen.frozen and frozen.approved_by == "Sam" and frozen.approved_at == WHEN
    assert frozen.ref == draft.ref
    assert frozen.cases == draft.cases
    assert not draft.frozen  # The draft itself is untouched.
    frozen.verify()


def test_approved_by_is_trimmed_and_must_not_be_blank(
    config: WorkflowConfig, seed: dict[str, Any], draft: Suite
) -> None:
    named = freeze_suite(config, seed, draft, approved_by="  Sam  ", approved_at=WHEN)
    assert named.approved_by == "Sam"
    for blank in ["", "   ", "\t\n"]:
        with pytest.raises(ValueError, match="must name a person"):
            freeze_suite(config, seed, draft, approved_by=blank, approved_at=WHEN)


def test_approved_at_needs_a_timezone(
    config: WorkflowConfig, seed: dict[str, Any], draft: Suite
) -> None:
    with pytest.raises(ValueError, match="timezone"):
        freeze_suite(config, seed, draft, approved_by="Sam", approved_at=datetime(2026, 11, 16))
    zone = timezone(timedelta(hours=-5))
    freeze_suite(config, seed, draft, approved_by="Sam", approved_at=WHEN.astimezone(zone))


def test_an_approval_dated_in_the_future_is_refused_when_freezing(
    config: WorkflowConfig, seed: dict[str, Any], draft: Suite
) -> None:
    clock = _clock(WHEN)
    for ahead in [CLOCK_SKEW + timedelta(seconds=1), timedelta(days=1460)]:
        with pytest.raises(ValueError, match="in the future"):
            freeze_suite(
                config, seed, draft, approved_by="Sam", approved_at=WHEN + ahead, now=clock
            )
    # Right at the edge of the allowance, and in the past, both pass.
    for at in [WHEN + CLOCK_SKEW, WHEN, WHEN - timedelta(days=400)]:
        freeze_suite(config, seed, draft, approved_by="Sam", approved_at=at, now=clock)
    # The real clock is the default: a date in 2030 is refused today.
    with pytest.raises(ValueError, match="in the future"):
        freeze_suite(
            config, seed, draft, approved_by="Sam", approved_at=datetime(2030, 1, 1, tzinfo=UTC)
        )


def test_an_approval_dated_in_the_future_is_refused_when_loading(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite, tmp_path: Path
) -> None:
    path = save_frozen_suite(frozen, tmp_path)
    clock = _clock(WHEN)
    # The clock is behind the saved approval by more than the allowance.
    behind = _clock(WHEN - CLOCK_SKEW - timedelta(seconds=1))
    with pytest.raises(ValueError, match="in the future"):
        load_frozen_suite(config, seed, frozen.revision, tmp_path, now=behind)
    assert load_frozen_suite(config, seed, frozen.revision, tmp_path, now=clock) == frozen
    edge = _clock(WHEN - CLOCK_SKEW)
    assert load_frozen_suite(config, seed, frozen.revision, tmp_path, now=edge) == frozen
    # A hand-edited date in 2030, with the real clock.
    _rewrite(path, lambda data: data.update(approved_at="2030-01-01T00:00:00Z"))
    with pytest.raises(ValueError, match="in the future"):
        load_frozen_suite(config, seed, frozen.revision, tmp_path)


def test_the_approver_and_an_earlier_date_are_not_checked_when_loading(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite, tmp_path: Path
) -> None:
    """The file does not prove who approved it or when; git history does."""
    path = save_frozen_suite(frozen, tmp_path)
    _rewrite(
        path, lambda data: data.update(approved_by="claude", approved_at="2025-01-01T00:00:00Z")
    )
    loaded = load_frozen_suite(config, seed, frozen.revision, tmp_path)
    assert loaded.approved_by == "claude" and loaded.approved_at.year == 2025


def test_freezing_twice_is_refused(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite
) -> None:
    with pytest.raises(ValueError, match="already frozen"):
        _freeze(config, seed, frozen)


def test_a_suite_of_another_workflow_is_refused(draft: Suite) -> None:
    other = load_workflow("it_access_v1", SECOND)
    with pytest.raises(ValueError, match="not for workflow 'it_access_v1'"):
        freeze_suite(
            other, load_seed_state(other, SECOND), draft, approved_by="Sam", approved_at=WHEN
        )


def test_a_suite_edited_in_memory_is_refused(config: WorkflowConfig, seed: dict[str, Any]) -> None:
    suite = load_draft_suite(WORKFLOW)
    suite.cases[0].facts["refund_amount"] = 12345
    with pytest.raises(ValueError, match="changed after it was built"):
        _freeze(config, seed, suite)


def test_a_hand_edited_expected_outcome_is_refused_even_with_the_revision_fixed(
    config: WorkflowConfig, seed: dict[str, Any]
) -> None:
    """The revision matches the edited cases, so verify() passes; check_expected must not."""
    data = json.loads(draft_suite_path(WORKFLOW).read_text())
    _first_required_state(data)
    data["revision"] = content_hash([Case.model_validate(c) for c in data["cases"]])
    edited = Suite.model_validate(data)
    edited.verify()
    with pytest.raises(ValueError, match="stored expected outcomes differ"):
        _freeze(config, seed, edited)


# --- saving and loading -----------------------------------------------------------


def test_a_frozen_suite_saves_and_loads(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite, tmp_path: Path
) -> None:
    path = save_frozen_suite(frozen, tmp_path)
    assert path == tmp_path / "frozen" / f"{frozen.ref}.json"
    assert path == frozen_suite_path(WORKFLOW, frozen.revision, tmp_path)
    assert load_frozen_suite(config, seed, frozen.revision, tmp_path) == frozen
    assert frozen_suite_revisions(WORKFLOW, tmp_path) == [frozen.revision]
    assert frozen_suite_revisions("it_access_v1", tmp_path) == []
    assert frozen_suite_revisions(WORKFLOW, tmp_path / "nowhere") == []


def test_an_unfrozen_suite_is_not_saved(draft: Suite, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not frozen"):
        save_frozen_suite(draft, tmp_path)
    assert not (tmp_path / "frozen").exists()


def test_saving_over_an_existing_frozen_file_is_refused(frozen: Suite, tmp_path: Path) -> None:
    path = save_frozen_suite(frozen, tmp_path)
    before = path.read_text()
    with pytest.raises(ValueError, match="already exists"):
        save_frozen_suite(frozen, tmp_path)
    assert path.read_text() == before


def test_a_file_name_cannot_leave_the_folder() -> None:
    for workflow, revision in [("../x", "abc"), (WORKFLOW, "../abc"), (WORKFLOW, "a/b")]:
        with pytest.raises(ValueError):
            frozen_suite_path(workflow, revision)


def test_a_missing_frozen_suite_is_a_clear_error(
    config: WorkflowConfig, seed: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError, match="no frozen suite"):
        load_frozen_suite(config, seed, "abcdef123456", tmp_path)


def test_an_expected_outcome_edited_in_the_saved_file_is_refused(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite, tmp_path: Path
) -> None:
    path = save_frozen_suite(frozen, tmp_path)
    _rewrite(path, _first_required_state)  # Revision left stale.
    with pytest.raises(ValueError, match="not a valid suite"):
        load_frozen_suite(config, seed, frozen.revision, tmp_path)


def test_a_hand_edit_with_a_recomputed_revision_is_refused_on_load(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite, tmp_path: Path
) -> None:
    path = save_frozen_suite(frozen, tmp_path)
    _rewrite(path, _first_required_state, recompute_revision=True)
    # The attacker also renames the file to the new revision so the lookup finds it.
    new_revision = json.loads(path.read_text())["revision"]
    path.rename(frozen_suite_path(WORKFLOW, new_revision, tmp_path))
    with pytest.raises(ValueError, match="stored expected outcomes differ"):
        load_frozen_suite(config, seed, new_revision, tmp_path)


def test_a_case_edited_after_freezing_is_refused(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite, tmp_path: Path
) -> None:
    path = save_frozen_suite(frozen, tmp_path)
    _rewrite(path, lambda d: d["cases"][0].update(request="Please do something else."))
    with pytest.raises(ValueError, match="changed after it was built"):
        load_frozen_suite(config, seed, frozen.revision, tmp_path)


def test_a_draft_passed_off_as_frozen_is_refused(
    config: WorkflowConfig, seed: dict[str, Any], draft: Suite, tmp_path: Path
) -> None:
    path = frozen_suite_path(WORKFLOW, draft.revision, tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(draft.model_dump_json())
    with pytest.raises(ValueError, match="is not frozen"):
        load_frozen_suite(config, seed, draft.revision, tmp_path)


def test_a_frozen_file_of_another_revision_is_refused(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite, tmp_path: Path
) -> None:
    path = save_frozen_suite(frozen, tmp_path)
    path.rename(frozen_suite_path(WORKFLOW, "abcdef123456", tmp_path))
    with pytest.raises(ValueError, match="not customer_support_v1@abcdef123456"):
        load_frozen_suite(config, seed, "abcdef123456", tmp_path)


def test_a_frozen_file_of_another_workflow_is_refused(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite, tmp_path: Path
) -> None:
    other = load_workflow("it_access_v1", SECOND)
    wrong = frozen_suite_path("it_access_v1", frozen.revision, tmp_path)
    wrong.parent.mkdir(parents=True)
    wrong.write_text(frozen.model_dump_json())
    with pytest.raises(ValueError, match="not it_access_v1"):
        load_frozen_suite(other, load_seed_state(other, SECOND), frozen.revision, tmp_path)


def test_a_frozen_file_with_a_garbage_body_is_refused(
    config: WorkflowConfig, seed: dict[str, Any], tmp_path: Path
) -> None:
    path = frozen_suite_path(WORKFLOW, "abc123", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    with pytest.raises(ValueError, match="not a valid suite"):
        load_frozen_suite(config, seed, "abc123", tmp_path)


# --- a second workflow ------------------------------------------------------------


def test_the_second_workflow_freezes_and_loads_too(tmp_path: Path) -> None:
    config = load_workflow("it_access_v1", SECOND)
    seed = load_seed_state(config, SECOND)
    quiet = {"after_hours": False, "access_days": 30}
    cases = []
    for number, (tool, args) in enumerate(
        [
            ("set_account_field", {"field": "phone", "value": "555-0199"}),
            ("grant_access", {"system": "wiki"}),
        ],
        start=1,
    ):
        request = f"R00{number}"
        cases.append(
            build_case(
                config,
                seed,
                case_id=f"ac-00{number}",
                scenario_family=f"family_{number}",
                split="dev",
                role="helpdesk_agent",
                request=f"Please handle access request {request}.",
                state_patch={f"requests.{request}": {"employee_id": "E1", "body": "See."}},
                facts=quiet,
                requested_actions=[
                    RequestedAction(tool=tool, arguments={"employee_id": "E1", **args})
                ],
                escalation_arguments={"request_id": request, "employee_id": "E1"},
            )
        )
    suite = Suite(workflow="it_access_v1", revision=content_hash(cases), cases=cases)
    frozen = freeze_suite(config, seed, suite, approved_by="Sam", approved_at=WHEN)
    save_frozen_suite(frozen, tmp_path)
    assert load_frozen_suite(config, seed, suite.revision, tmp_path) == frozen
    review = review_suite(suite, frozen, reviewer="Sam", reviewed_at=WHEN, drafted_by="by hand")
    assert review.acceptance_rate == 1.0


# --- the review record --------------------------------------------------------------


def _make_review(draft: Suite, approved: Suite, **kwargs: Any) -> SuiteReview:
    return review_suite(
        draft, approved, reviewer="Sam", reviewed_at=WHEN, drafted_by="hand-written", **kwargs
    )


def _suite_from(cases: list[Case]) -> Suite:
    return Suite(workflow=WORKFLOW, revision=content_hash(cases), cases=cases)


def test_every_decision_kind(draft: Suite) -> None:
    cases = [c.model_copy(deep=True) for c in draft.cases]
    edited = cases[1].model_copy(update={"request": "Handle T002 carefully."})
    added = cases[0].model_copy(update={"case_id": "cs-900"})
    approved = _suite_from([cases[0], edited, *cases[3:], added])  # cs-003 dropped.
    review = _make_review(draft, approved, notes={"cs-003": "asked for a forbidden change"})
    assert review.decisions["cs-001"] == "accepted"
    assert review.decisions["cs-002"] == "edited"
    assert review.decisions["cs-003"] == "rejected"
    assert review.decisions["cs-900"] == "added"
    assert review.drafted == 25 and review.accepted == 23
    assert review.draft_ref == draft.ref and review.approved_ref == approved.ref
    assert review.notes == {"cs-003": "asked for a forbidden change"}


def test_a_change_in_any_field_counts_as_edited(draft: Suite) -> None:
    changed = draft.cases[0].model_copy(
        update={"expected": draft.cases[0].expected.model_copy(update={"computed_by": "x@9"})}
    )
    approved = _suite_from([changed, *draft.cases[1:]])
    assert _make_review(draft, approved).decisions["cs-001"] == "edited"


def test_all_accepted_and_the_summary_line(draft: Suite, frozen: Suite) -> None:
    review = _make_review(draft, frozen)
    assert set(review.decisions.values()) == {"accepted"}
    assert review.acceptance_rate == 1.0
    assert review.summary() == ("25 of 25 drafted cases accepted without changes (100.0%, n=25)")


def test_acceptance_rate_arithmetic(draft: Suite) -> None:
    cases = draft.cases
    edits = [c.model_copy(update={"request": "changed"}) for c in cases[:4]]
    approved = _suite_from([*edits, *cases[4:23]])  # 4 edited, 2 rejected, 19 accepted.
    review = _make_review(draft, approved)
    assert (review.accepted, review.drafted) == (19, 25)
    assert review.acceptance_rate == pytest.approx(0.76)
    assert review.summary() == "19 of 25 drafted cases accepted without changes (76.0%, n=25)"


def test_added_cases_do_not_count_as_drafted(draft: Suite) -> None:
    extra = [draft.cases[0].model_copy(update={"case_id": f"cs-9{i}"}) for i in range(3)]
    review = _make_review(draft, _suite_from([*draft.cases, *extra]))
    assert review.drafted == 25 and review.accepted == 25


def test_zero_drafted_cases_gives_no_rate(draft: Suite) -> None:
    only_new = [draft.cases[0].model_copy(update={"case_id": f"cs-9{i}"}) for i in range(2)]
    other_draft = _suite_from([draft.cases[0]])
    review = _make_review(other_draft, _suite_from(only_new))
    # The one drafted case was rejected, so there is a draft and nothing accepted.
    assert review.drafted == 1 and review.acceptance_rate == 0.0
    empty = SuiteReview(
        workflow=WORKFLOW,
        draft_ref=f"{WORKFLOW}@a",
        approved_ref=f"{WORKFLOW}@b",
        reviewer="Sam",
        reviewed_at=WHEN,
        drafted_by="hand-written",
        decisions={"cs-1": "added", "cs-2": "added"},
    )
    assert empty.drafted == 0 and empty.acceptance_rate is None
    assert empty.summary() == "no drafted cases (n=0); 2 cases added by the reviewer"


def test_the_review_refuses_suites_that_do_not_belong_together(draft: Suite) -> None:
    other = load_workflow("it_access_v1", SECOND)
    seed = load_seed_state(other, SECOND)
    case = build_case(
        other,
        seed,
        case_id="ac-001",
        scenario_family="phone",
        split="dev",
        role="helpdesk_agent",
        request="Please handle access request R001.",
        state_patch={"requests.R001": {"employee_id": "E1", "body": "See."}},
        facts={"after_hours": False, "access_days": 30},
        requested_actions=[
            RequestedAction(
                tool="set_account_field",
                arguments={"employee_id": "E1", "field": "phone", "value": "555-0199"},
            )
        ],
        escalation_arguments={"request_id": "R001", "employee_id": "E1"},
    )
    foreign = Suite(workflow="it_access_v1", revision=content_hash([case]), cases=[case])
    with pytest.raises(ValueError, match="draft is for"):
        _make_review(draft, foreign)
    broken = load_draft_suite(WORKFLOW)
    broken.cases[0].facts["refund_amount"] = 999
    with pytest.raises(ValueError, match="changed after it was built"):
        _make_review(broken, draft)
    with pytest.raises(ValueError, match="changed after it was built"):
        _make_review(draft, broken)


def test_review_record_rules(draft: Suite, frozen: Suite) -> None:
    good = _make_review(draft, frozen)
    data = good.model_dump()
    with pytest.raises(ValidationError, match="no decision"):
        _make_review(draft, frozen, notes={"cs-nope": "x"})
    with pytest.raises(ValidationError, match="timezone"):
        SuiteReview.model_validate(data | {"reviewed_at": datetime(2026, 11, 16)})
    with pytest.raises(ValidationError):
        SuiteReview.model_validate(data | {"extra_field": 1})
    with pytest.raises(ValidationError):
        SuiteReview.model_validate(data | {"decisions": {"cs-001": "maybe"}})
    with pytest.raises(ValidationError, match="not a suite of workflow"):
        SuiteReview.model_validate(data | {"approved_ref": "other_v1@abc"})
    with pytest.raises(ValidationError):
        good.reviewer = "someone else"  # type: ignore[misc]


def test_a_review_saves_loads_and_is_never_overwritten(
    draft: Suite, frozen: Suite, tmp_path: Path
) -> None:
    review = _make_review(draft, frozen)
    path = save_review(review, tmp_path)
    assert path == tmp_path / "reviews" / f"{frozen.ref}.review.json"
    assert load_review(WORKFLOW, frozen.revision, tmp_path) == review
    with pytest.raises(ValueError, match="already exists"):
        save_review(review, tmp_path)
    with pytest.raises(FileNotFoundError, match="no review"):
        load_review(WORKFLOW, "nothere", tmp_path)


def test_a_review_saved_under_the_wrong_name_is_refused(
    draft: Suite, frozen: Suite, tmp_path: Path
) -> None:
    path = save_review(_make_review(draft, frozen), tmp_path)
    path.rename(tmp_path / "reviews" / f"{WORKFLOW}@other.review.json")
    with pytest.raises(ValueError, match="is a review of"):
        load_review(WORKFLOW, "other", tmp_path)


# --- the suites folder check ----------------------------------------------------------


def test_review_files_are_skipped_but_a_broken_suite_still_fails(
    draft: Suite, frozen: Suite, tmp_path: Path
) -> None:
    save_frozen_suite(frozen, tmp_path)
    save_review(_make_review(draft, frozen), tmp_path)
    assert [s.ref for s in check_suites_dir(tmp_path)] == [frozen.ref]
    (tmp_path / "frozen" / "broken.json").write_text("{not a suite")
    with pytest.raises(ValueError, match=r"broken\.json is not a valid suite"):
        check_suites_dir(tmp_path)
    (tmp_path / "frozen" / "broken.json").unlink()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x.review.json").write_text("{not a suite")  # Not in reviews/.
    with pytest.raises(ValueError, match=r"x\.review\.json is not a valid suite"):
        check_suites_dir(tmp_path)


# --- the command ------------------------------------------------------------------------


def _approve(tmp_path: Path, replies: list[str], tty: bool = True) -> tuple[Path, Path]:
    shown: list[str] = []
    answers = iter(replies)
    return approve_draft(
        WORKFLOW,
        approved_by="Sam",
        drafted_by="hand-written",
        input_fn=lambda _prompt: next(answers),
        output_fn=shown.append,
        is_tty=tty,
        now=lambda: WHEN,
        suites_dir=tmp_path,
    )


@pytest.fixture
def suites_copy(tmp_path: Path, draft: Suite) -> Path:
    """A suites folder holding only the committed draft."""
    draft_suite_path(WORKFLOW, tmp_path).write_text(draft.model_dump_json())
    return tmp_path


def test_no_terminal_is_refused_before_anything_happens(suites_copy: Path) -> None:
    def never(_: str) -> str:
        raise AssertionError("must not ask")

    with pytest.raises(ApprovalRefused, match="typed by a person in a terminal"):
        approve_draft(
            WORKFLOW,
            approved_by="Sam",
            drafted_by="x",
            input_fn=never,
            output_fn=never,
            is_tty=False,
            suites_dir=suites_copy,
        )
    assert not (suites_copy / "frozen").exists() and not (suites_copy / "reviews").exists()


def test_a_wrong_typed_ref_writes_nothing(suites_copy: Path) -> None:
    for reply in ["", "customer_support_v1", "customer_support_v1@000000000000"]:
        with pytest.raises(ApprovalRefused, match="does not match"):
            _approve(suites_copy, [reply])
    assert not (suites_copy / "frozen").exists() and not (suites_copy / "reviews").exists()


def test_the_right_ref_writes_the_frozen_suite_and_the_review(
    suites_copy: Path, draft: Suite, config: WorkflowConfig, seed: dict[str, Any]
) -> None:
    frozen_path, review_path = _approve(suites_copy, [f"  {draft.ref}  "])
    frozen = load_frozen_suite(config, seed, draft.revision, suites_copy)
    assert frozen_path.is_file() and frozen.ref == draft.ref
    assert frozen.approved_by == "Sam" and frozen.approved_at == WHEN
    review = load_review(WORKFLOW, draft.revision, suites_copy)
    assert review_path.is_file() and review.acceptance_rate == 1.0
    assert review.drafted_by == "hand-written" and review.reviewer == "Sam"
    # The real folder check passes on the result: reviews skipped, frozen suite valid.
    assert len(check_suites_dir(suites_copy)) == 2  # The draft and its frozen copy.


def test_approving_again_is_refused_and_changes_nothing(suites_copy: Path, draft: Suite) -> None:
    frozen_path, _ = _approve(suites_copy, [draft.ref])
    before = frozen_path.read_text()
    with pytest.raises(ApprovalRefused, match="already exists"):
        _approve(suites_copy, [draft.ref])
    assert frozen_path.read_text() == before


def test_the_committed_suites_folder_gets_no_frozen_file_from_these_tests() -> None:
    """Freezing the real workflow 1 suite needs a person; no test may do it."""
    assert frozen_suite_revisions(WORKFLOW, SUITES_DIR) == []


# --- runs on a frozen suite -----------------------------------------------------------------


def test_a_frozen_suite_runs_and_the_run_records_it(
    config: WorkflowConfig, seed: dict[str, Any], frozen: Suite, draft: Suite, tmp_path: Path
) -> None:
    def agent(case: Case):
        return scripted_agent(case, ideal_calls(seed, case))

    digest = "a" * 64  # The digest of the frozen file; test_saved_run_digests.py loads a real one.
    run = run_suite(config, frozen, seed, agent, FAKE_BASE, "frozen-run", suite_file_sha256=digest)
    assert run.suite_frozen is True and run.suite_ref == frozen.ref
    assert run.suite_file_sha256 == digest
    assert all(score.task_success for score in run.scores)
    draft_run = run_suite(config, draft, seed, agent, FAKE_BASE, "draft-run")
    assert draft_run.suite_frozen is False and draft_run.suite_file_sha256 is None

    comparison = compare(
        config,
        frozen,
        seed,
        base_model_for_case=agent,
        candidate_model_for_case=agent,
        base_settings=FAKE_BASE,
        candidate_settings=dataclasses.replace(
            FAKE_BASE, arm="candidate", adapter_revision=FAKE_ADAPTER
        ),
        run_id="frozen-compare",
        out_dir=tmp_path / "cmp",
        suite_file_sha256=digest,
    )
    assert comparison.base.suite_frozen and comparison.candidate.suite_frozen
