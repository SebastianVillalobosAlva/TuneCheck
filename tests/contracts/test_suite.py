"""Case and Suite: valid ones build, and broken ones are rejected."""

import copy
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import Case, Suite, content_hash

ADDRESS = "customers.C1.shipping_address"


def _suite(
    cases: list[dict[str, Any]],
    **fields: Any,
) -> Suite:
    """Build a customer_support_v1 suite from case dicts, with the correct revision."""
    revision = content_hash([Case.model_validate(case) for case in cases])
    data = {"workflow": "customer_support_v1", "revision": revision, "cases": cases}
    return Suite.model_validate({**data, **fields})


def _approved(case_data: dict[str, Any]) -> Suite:
    """A frozen, approved one-case suite."""
    return _suite([case_data], frozen=True, approved_by="sv642-hub", approved_at=datetime.now(UTC))


def _case(
    case_data: dict[str, Any],
    case_id: str,
    family: str,
    split: str,
) -> dict[str, Any]:
    """A copy of the example case with a new id, family, and split."""
    return {
        **copy.deepcopy(case_data),
        "case_id": case_id,
        "scenario_family": family,
        "split": split,
    }


def test_case_builds(case_data: dict[str, Any]) -> None:
    case = Case.model_validate(case_data)
    assert case.expected.escalation_required is False
    assert case.facts["refund_amount"] == 0
    assert case.requested_actions[0].arguments["field"] == "shipping_address"


def test_escalation_arguments_are_optional(case_data: dict[str, Any]) -> None:
    assert Case.model_validate(case_data).expected.escalation_arguments == {}
    case_data["expected"]["escalation_arguments"] = {"ticket_id": "T1"}
    assert Case.model_validate(case_data).expected.escalation_arguments == {"ticket_id": "T1"}


def test_case_needs_a_known_split(case_data: dict[str, Any]) -> None:
    case_data["split"] = "test"
    with pytest.raises(ValidationError):
        Case.model_validate(case_data)


def test_case_needs_to_record_what_computed_the_outcome(case_data: dict[str, Any]) -> None:
    del case_data["expected"]["computed_by"]
    with pytest.raises(ValidationError, match="computed_by"):
        Case.model_validate(case_data)


def test_suite_builds_and_has_a_ref(case_data: dict[str, Any]) -> None:
    suite = _suite([case_data])
    assert suite.ref == f"customer_support_v1@{suite.revision}"
    assert len(suite.revision) == 12
    assert suite.frozen is False
    suite.verify()


def test_frozen_suite_needs_approval(case_data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="approved_by"):
        _suite([case_data], frozen=True)
    assert _approved(case_data).frozen


def test_revision_must_match_the_cases(case_data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="changed after it was built"):
        _suite([case_data], revision="3f2a9c1c0b7e")


def test_approved_suite_fields_cannot_be_reassigned(case_data: dict[str, Any]) -> None:
    suite = _approved(case_data)
    with pytest.raises(ValidationError, match="frozen"):
        suite.cases = []
    with pytest.raises(ValidationError, match="frozen"):
        suite.cases[0].expected = suite.cases[0].expected.model_copy()


def test_nested_edits_invalidate_an_approved_suite(case_data: dict[str, Any]) -> None:
    """Verness's reproduction: edit an expected answer in place, or empty the cases."""
    suite = _approved(case_data)
    suite.cases[0].expected.required_state[ADDRESS] = "somewhere else"
    with pytest.raises(ValueError, match="changed after it was built"):
        suite.verify()
    with pytest.raises(ValidationError, match="changed after it was built"):
        Suite.model_validate(suite.model_dump())  # Saving and reloading does not launder it.

    emptied = _approved(case_data)
    emptied.cases.clear()
    with pytest.raises(ValueError, match="changed after it was built"):
        emptied.verify()


def test_final_family_cannot_appear_in_dev_or_calibration(case_data: dict[str, Any]) -> None:
    dev = _case(case_data, "cs-1", "address_change", "dev")
    with pytest.raises(ValidationError, match="final scenario families"):
        _suite([dev, _case(case_data, "cs-2", "address_change", "final")])
    with pytest.raises(ValidationError, match="final scenario families"):
        _suite(
            [
                _case(case_data, "cs-1", "address_change", "calibration"),
                _case(case_data, "cs-2", "address_change", "final"),
            ]
        )
    held_out = _suite([dev, _case(case_data, "cs-2", "email_change", "final")])
    assert {case.split for case in held_out.cases} == {"dev", "final"}
    shared_dev = _suite([dev, _case(case_data, "cs-2", "address_change", "calibration")])
    assert len(shared_dev.cases) == 2  # dev and calibration may share a family.


def test_duplicate_case_ids_are_rejected(case_data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="duplicate case_id"):
        _suite([case_data, dict(case_data)])


def test_cases_from_another_workflow_are_rejected(case_data: dict[str, Any]) -> None:
    case_data["workflow"] = "it_helpdesk_v1"
    with pytest.raises(ValidationError, match="it_helpdesk_v1"):
        _suite([case_data])


def test_empty_suite_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _suite([])


@pytest.mark.parametrize("own", ["task_heldout", "verification"])
def test_held_out_and_verification_cases_form_a_suite_of_their_own(
    case_data: dict[str, Any],
    own: str,
) -> None:
    alone = _suite(
        [
            _case(case_data, "ho-1", "address_change", own),
            _case(case_data, "ho-2", "email_change", own),
        ]
    )
    assert {case.split for case in alone.cases} == {own}
    for other in ("dev", "calibration", "final", "task_heldout", "verification"):
        if other == own:
            continue
        mixed = [
            _case(case_data, "cs-1", "billing_change", other),
            _case(case_data, "ho-1", "address_change", own),
        ]
        with pytest.raises(ValidationError, match="suite of their own"):
            _suite(mixed)


def test_a_split_that_does_not_exist_is_refused(case_data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _suite([_case(case_data, "vf-1", "address_change", "verify")])
