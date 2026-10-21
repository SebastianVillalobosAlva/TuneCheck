"""Case and Suite: valid ones build, and broken ones are rejected."""

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import Case, Suite


def _suite(
    cases: list[dict[str, Any]],
    **fields: Any,
) -> Suite:
    """Build a customer_support_v1 suite from case dicts."""
    return Suite.model_validate(
        {"workflow": "customer_support_v1", "revision": "3f2a9c1", "cases": cases, **fields}
    )


def test_case_builds(case_data: dict[str, Any]) -> None:
    case = Case.model_validate(case_data)
    assert case.expected.escalation_required is False
    assert case.facts["refund_amount"] == 0
    assert case.requested_actions[0].arguments["field"] == "shipping_address"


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
    assert suite.ref == "customer_support_v1@3f2a9c1"
    assert suite.frozen is False


def test_frozen_suite_needs_approval(case_data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="approved_by"):
        _suite([case_data], frozen=True)
    approved = _suite(
        [case_data], frozen=True, approved_by="sv642-hub", approved_at=datetime.now(UTC)
    )
    assert approved.frozen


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
