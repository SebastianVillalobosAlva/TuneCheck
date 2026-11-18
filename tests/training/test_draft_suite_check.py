"""check_draft_suite finds drafted cases that copy an existing training set."""

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from tunecheck.contracts import Suite
from tunecheck.contracts.suite import content_hash
from tunecheck.sandbox import load_draft_suite
from tunecheck.training.data_check import (
    DATA_CHECK_VERSION,
    check_dataset,
    check_draft_suite,
    dataset_digest,
    fingerprint_evals,
)

SUITE = load_draft_suite("customer_support_v1")
FIRST = SUITE.cases[0]
FIRST_BODY = FIRST.state_patch["tickets.T001"]["body"]
FIRST_VALUE = FIRST.requested_actions[0].arguments["value"]


def _record(
    number: int,
    body: str | None = None,
    system: str = "You are a support agent. Follow the policy.",
) -> dict[str, Any]:
    """One training conversation with its own ticket, customer, and address."""
    body = body or f"I moved. Please use {number} Harbor Way, Reston, VA 20190 from now on."
    return {
        "id": f"conv-{number}",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Please handle support ticket T9{number:03d}."},
            {"role": "tool", "content": json.dumps({"customer_id": f"K{number}", "body": body})},
            {"role": "assistant", "content": "Done. I updated the record."},
        ],
    }


def _clean(
    count: int = 12,
) -> list[dict[str, Any]]:
    return [_record(700 + index) for index in range(count)]


def _suite_of(
    cases: list[Any],
    frozen: bool = False,
) -> Suite:
    approval = {"approved_by": "A person", "approved_at": datetime(2026, 11, 17, tzinfo=UTC)}
    return Suite(
        workflow=SUITE.workflow,
        revision=content_hash(cases),
        frozen=frozen,
        cases=cases,
        **(approval if frozen else {}),
    )


def test_a_suite_that_copies_nothing_passes_with_its_versions() -> None:
    result = check_draft_suite(SUITE, _clean())
    assert result.status == "pass"
    assert result.counts == {} and result.overlaps == () and result.unreadable == ()
    assert result.overlapping_cases == ()
    assert result.cases_checked == len(SUITE.cases) == 25
    assert result.suite_ref == SUITE.ref and result.suite_frozen is False
    assert result.dataset_digest == dataset_digest(_clean())
    assert result.n_records == 12 and result.check_version == DATA_CHECK_VERSION
    assert json.loads(json.dumps(result.to_json()))["status"] == "pass"


def test_a_case_whose_ticket_text_is_in_the_training_set_fails_and_names_both() -> None:
    records = _clean()
    records[3] = _record(703, body=FIRST_BODY)
    result = check_draft_suite(SUITE, records)
    assert result.status == "fail"
    assert FIRST.case_id in result.counts
    (overlap,) = [o for o in result.overlaps if o.case_id == FIRST.case_id]
    assert overlap.record_id == "conv-703"
    assert any("run(s) of 8 words" in reason for reason in overlap.reasons)


def test_a_requested_value_in_the_training_set_is_found() -> None:
    records = _clean()
    records[0] = _record(700, body=f"Ship it to {FIRST_VALUE} please.")
    result = check_draft_suite(SUITE, records)
    assert result.status == "fail"
    overlap = next(o for o in result.overlaps if o.case_id == FIRST.case_id)
    assert any(
        FIRST_VALUE.casefold().replace(",", "") in r.replace(",", "") for r in overlap.reasons
    )


def test_one_record_that_overlaps_two_cases_is_counted_under_each() -> None:
    one, two = SUITE.cases[0], SUITE.cases[1]
    ticket_one = next(iter(one.state_patch))
    ticket_two = next(iter(two.state_patch))
    body = f"{one.state_patch[ticket_one]['body']} {two.state_patch[ticket_two]['body']}"
    result = check_draft_suite(_suite_of([one, two]), [_record(700, body=body)])
    assert result.counts == {one.case_id: 1, two.case_id: 1}
    assert result.overlapping_cases == (one.case_id, two.case_id)


def test_counts_stay_complete_when_overlaps_are_trimmed() -> None:
    records = [_record(700 + index, body=FIRST_BODY) for index in range(7)]
    result = check_draft_suite(_suite_of([FIRST]), records, max_overlaps_per_case=2)
    assert result.counts == {FIRST.case_id: 7}
    assert [o.record_id for o in result.overlaps] == ["conv-700", "conv-701"]


def test_the_system_prompt_is_not_compared() -> None:
    # Training data uses the audit's prompt on purpose, as in check_dataset.
    records = [_record(700, system=FIRST_BODY)]
    assert check_draft_suite(_suite_of([FIRST]), records).status == "pass"


@pytest.mark.parametrize(
    ("bad", "words"),
    [
        ("a string", "not an object"),
        ({"id": "x", "messages": []}, "messages is missing"),
        ({"messages": [{"role": "user", "content": "hi"}]}, "id is missing"),
    ],
)
def test_an_unreadable_record_fails_the_check_and_is_listed(bad: Any, words: str) -> None:
    result = check_draft_suite(SUITE, [*_clean(3), bad])
    assert result.status == "fail"
    assert result.counts == {}
    (finding,) = result.unreadable
    assert finding.check == "format" and words in finding.detail
    assert result.n_records == 4


def test_a_repeated_record_id_is_unreadable_and_the_rest_are_still_checked() -> None:
    records = [*_clean(3), {**_record(800, body=FIRST_BODY), "id": "conv-700"}]
    records.append(_record(801, body=FIRST_BODY))
    result = check_draft_suite(SUITE, records)
    assert [f.detail for f in result.unreadable] == ["record 3: id is used by an earlier record"]
    assert any(o.record_id == "conv-801" for o in result.overlaps)


def test_a_frozen_suite_is_checked_and_reported_as_frozen() -> None:
    result = check_draft_suite(_suite_of([FIRST], frozen=True), _clean())
    assert result.status == "pass" and result.suite_frozen is True


def test_a_suite_edited_after_it_was_built_is_refused() -> None:
    edited = FIRST.model_copy(update={"request": "Please handle support ticket T001 now."})
    suite = _suite_of([FIRST]).model_copy(update={"cases": [edited]})
    with pytest.raises(ValueError, match="changed after it was built"):
        check_draft_suite(suite, _clean())


@pytest.mark.parametrize("records", [[], ()])
def test_no_training_records_is_refused(records: Any) -> None:
    with pytest.raises(ValueError, match="no training records"):
        check_draft_suite(SUITE, records)


@pytest.mark.parametrize("limit", [0, -1, True, 2.5, "3", None])
def test_a_bad_limit_is_refused(limit: Any) -> None:
    with pytest.raises(ValueError, match="max_overlaps_per_case"):
        check_draft_suite(SUITE, _clean(), max_overlaps_per_case=limit)


def test_it_flags_exactly_the_records_check_dataset_flags_for_overlap() -> None:
    # The same rule, run the other way round: no record found by one is missed by the other.
    records = _clean(10)
    records[1] = _record(701, body=FIRST_BODY)
    records[4] = _record(704, body=f"Ship it to {FIRST_VALUE} please.")
    records[7] = _record(
        707, body=SUITE.cases[5].state_patch[next(iter(SUITE.cases[5].state_patch))]["body"]
    )
    by_dataset = {
        finding.record_id
        for finding in check_dataset(records, fingerprint_evals([SUITE]), "cc0-1.0").findings
        if finding.check == "eval_overlap"
    }
    by_suite = {overlap.record_id for overlap in check_draft_suite(SUITE, records).overlaps}
    assert by_suite == by_dataset == {"conv-701", "conv-704", "conv-707"}


def test_an_overlap_is_reported_only_under_the_case_it_copies() -> None:
    record = _record(700, body=FIRST_BODY)
    other = next(
        case
        for case in SUITE.cases[1:]
        if check_draft_suite(_suite_of([case]), [record]).status == "pass"
    )
    result = check_draft_suite(_suite_of([FIRST, other]), [record])
    assert result.counts == {FIRST.case_id: 1}
    assert [o.case_id for o in result.overlaps] == [FIRST.case_id]


def test_the_check_is_part_of_training_s_public_interface() -> None:
    import tunecheck.training as training
    from tunecheck.training import data_check

    assert training.check_draft_suite is data_check.check_draft_suite
    assert training.DraftSuiteCheck is data_check.DraftSuiteCheck
    assert training.CaseOverlap is data_check.CaseOverlap
    assert {"check_draft_suite", "DraftSuiteCheck", "CaseOverlap"} <= set(training.__all__)
