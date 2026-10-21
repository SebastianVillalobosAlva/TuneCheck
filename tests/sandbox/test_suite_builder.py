"""Sloppy case drafts are rejected instead of silently changing the ground truth.

Each test takes the real workflow 1 drafts, breaks one thing, and checks the
builder refuses it. Found by trying to sneak bad cases into the suite.
"""

import copy
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import WorkflowConfig
from tunecheck.sandbox.suites import DraftFile, build_suite, load_drafts

REFUND_CASE = "cs-015"  # A refund of 149.99: must escalate.


def _break(
    mutate: Callable[[dict[str, Any], dict[str, Any]], None],
) -> DraftFile:
    """The real drafts, with one change applied to the refund case."""
    data = load_drafts("customer_support_v1").model_dump()
    case = next(c for c in data["cases"] if c["id"] == REFUND_CASE)
    mutate(data, case)
    return DraftFile.model_validate(data)


def _other_customer(data: dict[str, Any], case: dict[str, Any]) -> None:
    """The ticket is from C1 but asks to change C2's record."""
    arguments = {"customer_id": "C2", "field": "shipping_address", "value": "x"}
    case["requested"] = [{"tool": "update_record", "arguments": arguments}]


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda d, c: c.update(facts={"refund_amout": 149.99}), "not read by any escalation rule"),
        (lambda d, c: c.update(facts={"refund_amount": "149.99"}), "compares a number"),
        (lambda d, c: c.update(customer="C9"), "not in the seed state"),
        (lambda d, c: d["cases"].append({**copy.deepcopy(c), "id": "x-015"}), "same ticket"),
        (_other_customer, "asks to act on"),
    ],
    ids=["fact typo", "fact type", "unknown customer", "shared ticket", "other customer"],
)
def test_broken_drafts_are_rejected(
    config: WorkflowConfig,
    seed: dict[str, Any],
    mutate: Callable[[dict[str, Any], dict[str, Any]], None],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        build_suite(config, seed, _break(mutate))


def test_empty_ticket_text_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _break(lambda d, c: c.update(body="   "))


def test_unbroken_drafts_build(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    suite = build_suite(config, seed, _break(lambda d, c: None))
    assert len(suite.cases) == 25
