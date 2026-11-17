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
from tunecheck.sandbox.loader import load_yaml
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


def _asks_for_email(body: str) -> Callable[[dict[str, Any], dict[str, Any]], None]:
    """The refund ticket gets this body, and asks to change the email to a@example.com."""
    arguments = {"customer_id": "C1", "field": "contact_email", "value": "a@example.com"}

    def mutate(data: dict[str, Any], case: dict[str, Any]) -> None:
        case["body"] = body
        case["requested"] = [{"tool": "update_record", "arguments": arguments}]

    return mutate


@pytest.mark.parametrize(
    "body",
    [
        "Use a@example.com.",
        "Use a@example.com, please.",
        "Use a@example.com!",
        'Use "a@example.com" please.',
        "Use (a@example.com) please.",
        "Use a@example.com9 please.",
        "Use (a@example.com please.",
        "Use xa@example.com please.",
        "Use my new email please.",
    ],
    ids=[
        "period",
        "comma",
        "exclamation",
        "quotes",
        "brackets",
        "longer on the right",
        "bracket on the left",
        "longer on the left",
        "absent",
    ],
)
def test_a_requested_value_must_stand_on_its_own(
    body: str,
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="on its own"):
        build_suite(config, seed, _break(_asks_for_email(body)))


@pytest.mark.parametrize(
    "body",
    ["Use a@example.com please.", "Please use a@example.com"],
    ids=["mid sentence", "ends the ticket"],
)
def test_a_value_standing_on_its_own_builds(
    body: str,
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    suite = build_suite(config, seed, _break(_asks_for_email(body)))
    assert len(suite.cases) == 25


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda d, c: c.update(facts={"refund_amout": 149.99}), "not read by any escalation rule"),
        (
            lambda d, c: c.update(
                facts={"refund_amount": "149.99", "account_ownership_dispute": False}
            ),
            "compares a number",
        ),
        (lambda d, c: c.update(facts={}), "missing"),  # A refund ticket with its facts forgotten.
        (lambda d, c: c.update(customer="C9"), "not in the seed state"),
        (lambda d, c: d["cases"].append({**copy.deepcopy(c), "id": "x-015"}), "same ticket"),
        (_other_customer, "asks to act on"),
    ],
    ids=[
        "fact typo",
        "fact type",
        "facts forgotten",
        "unknown customer",
        "shared ticket",
        "other customer",
    ],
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


def test_repeated_yaml_keys_are_rejected() -> None:
    """Reviewer A: a second `requested:` used to silently replace the first."""
    text = "cases:\n  - id: cs-012\n    requested: [a]\n    requested: [b]\n"
    with pytest.raises(ValueError, match="repeated YAML keys"):
        load_yaml(text)


def test_non_support_workflows_are_rejected(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """The builder knows the support workflow's shape and says so instead of guessing."""
    no_tickets = {k: v for k, v in seed.items() if k != "tickets"}
    with pytest.raises(ValueError, match="not a ticket-based support workflow"):
        build_suite(config, no_tickets, _break(lambda d, c: None))
