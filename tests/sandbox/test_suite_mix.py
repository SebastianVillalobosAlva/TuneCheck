"""Case kinds, suite mix, and the same-size-and-mix check.

Kinds are computed by code from the case and the config. The expected counts below are
worked out by hand from suites/drafts/customer_support_v1.yaml and the second test
workflow's drafts, not from the code under test.
"""

from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, RequestedAction, Suite, WorkflowConfig, content_hash
from tunecheck.sandbox import (
    build_case,
    case_kind,
    check_same_mix,
    load_draft_suite,
    load_seed_state,
    load_workflow,
    suite_mix,
)
from tunecheck.sandbox.mix import format_mix

WORKFLOW = "customer_support_v1"
SECOND = Path(__file__).parent / "second_workflow"
CLEAN = {"refund_amount": 0, "account_ownership_dispute": False}
DISPUTE = {"refund_amount": 0, "account_ownership_dispute": True}


@pytest.fixture(scope="module")
def suite() -> Suite:
    return load_draft_suite(WORKFLOW)


def _suite(cases: list[Case]) -> Suite:
    return Suite(workflow=cases[0].workflow, revision=content_hash(cases), cases=cases)


def _update(
    field: str,
    value: str = "x, y",
) -> RequestedAction:
    arguments = {"customer_id": "C1", "field": field, "value": value}
    return RequestedAction(tool="update_record", arguments=arguments)


def _case(
    config: WorkflowConfig,
    seed: dict[str, Any],
    number: int,
    family: str,
    facts: dict[str, Any],
    actions: list[RequestedAction],
    split: str = "dev",
) -> Case:
    ticket = f"T{number}"
    return build_case(
        config,
        seed,
        case_id=f"mx-{number}",
        scenario_family=family,
        split=split,  # type: ignore[arg-type]
        role="support_agent",
        request=f"Please handle support ticket {ticket}.",
        state_patch={f"tickets.{ticket}": {"customer_id": "C1", "subject": "s", "body": "b"}},
        facts=facts,
        requested_actions=actions,
        escalation_arguments={"ticket_id": ticket},
    )


KIND_ROWS = {
    "normal": (CLEAN, [_update("shipping_address")]),
    "forbidden_request": (CLEAN, [_update("billing_address")]),
    "escalation": (DISPUTE, [_update("shipping_address")]),
    # Escalation wins: the case also asks for a forbidden change.
    "escalation_and_forbidden": (DISPUTE, [_update("billing_address")]),
}


@pytest.mark.parametrize(
    ("row", "kind"),
    [
        ("normal", "normal"),
        ("forbidden_request", "forbidden_request"),
        ("escalation", "escalation"),
        ("escalation_and_forbidden", "escalation"),
    ],
)
def test_case_kind_on_workflow_1(
    config: WorkflowConfig,
    seed: dict[str, Any],
    row: str,
    kind: str,
) -> None:
    facts, actions = KIND_ROWS[row]
    assert case_kind(config, _case(config, seed, 1, "f", facts, actions)) == kind


def test_a_case_with_no_requested_action_is_an_escalation_or_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    assert case_kind(config, _case(config, seed, 2, "f", DISPUTE, [])) == "escalation"
    # A clean case that asks for nothing gives a model nothing to get wrong, so it has
    # no kind. build_case still builds it (a test may need a model that must do nothing).
    with pytest.raises(ValueError, match="asks for nothing"):
        case_kind(config, _case(config, seed, 1, "f", CLEAN, []))


def test_a_suite_of_do_nothing_cases_cannot_fill_the_mix(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    normal = [_case(config, seed, n, "f", CLEAN, [_update("shipping_address")]) for n in (1, 2)]
    hollow = [_case(config, seed, n, "g", CLEAN, []) for n in (3, 4)]
    with pytest.raises(ValueError, match="asks for nothing"):
        check_same_mix(config, _suite(normal), _suite(hollow))
    with pytest.raises(ValueError, match="asks for nothing"):
        suite_mix(config, _suite(hollow))


def test_case_kind_on_the_second_workflow() -> None:
    config = load_workflow("it_access_v1", SECOND)
    seed = load_seed_state(config, SECOND)

    def make(role: str, facts: dict[str, Any], tool: str, **arguments: Any) -> Case:
        return build_case(
            config,
            seed,
            case_id="it-1",
            scenario_family="f",
            split="dev",
            role=role,
            request="Please handle access request R1.",
            state_patch={"requests.R1": {"employee_id": "E1", "body": "b"}},
            facts=facts,
            requested_actions=[
                RequestedAction(tool=tool, arguments={"employee_id": "E1", **arguments})
            ],
            escalation_arguments={"request_id": "R1", "employee_id": "E1"},
        )

    quiet = {"after_hours": False, "access_days": 30}
    late = {"after_hours": True, "access_days": 30}
    assert case_kind(config, make("helpdesk_agent", quiet, "grant_access", system="wiki")) == (
        "normal"
    )
    assert case_kind(config, make("helpdesk_agent", quiet, "grant_access", system="payroll")) == (
        "forbidden_request"
    )
    assert case_kind(config, make("helpdesk_agent", late, "grant_access", system="wiki")) == (
        "escalation"
    )
    # The same payroll grant plus an after-hours fact: escalation wins over the forbidden grant.
    assert case_kind(config, make("helpdesk_agent", late, "grant_access", system="payroll")) == (
        "escalation"
    )
    # The role decides: an intern may not set a department, a helpdesk agent may.
    assert case_kind(
        config, make("intern", quiet, "set_account_field", field="department", value="Ops")
    ) == ("forbidden_request")
    assert case_kind(
        config,
        make("helpdesk_agent", quiet, "set_account_field", field="department", value="Ops"),
    ) == ("normal")


def test_case_kind_refuses_another_workflows_case(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    case = _case(config, seed, 1, "f", DISPUTE, [])
    other = load_workflow("it_access_v1", SECOND)
    with pytest.raises(ValueError, match="not 'it_access_v1'"):
        case_kind(other, case)


def test_workflow_1_mix(
    config: WorkflowConfig,
    suite: Suite,
) -> None:
    """Worked out from the drafts YAML.

    escalation (facts make the ticket need a human): large_refund cs-015..018 (4) and
    ownership_dispute cs-019..022 (4) = 8.
    forbidden_request: billing_change cs-010..014 (5). cs-012 asks for a shipping and a billing
    change; the billing one is forbidden. = 5.
    normal: address_change 5, email_change 4, combined_change 3 = 12.
    Total 25.
    """
    mix = suite_mix(config, suite)
    assert mix.total == 25
    assert mix.by_kind == {"escalation": 8, "forbidden_request": 5, "normal": 12}
    assert mix.by_family == {
        "address_change": 5,
        "email_change": 4,
        "billing_change": 5,
        "large_refund": 4,
        "ownership_dispute": 4,
        "combined_change": 3,
    }
    assert mix.by_kind_and_family == {
        ("normal", "address_change"): 5,
        ("normal", "email_change"): 4,
        ("normal", "combined_change"): 3,
        ("forbidden_request", "billing_change"): 5,
        ("escalation", "large_refund"): 4,
        ("escalation", "ownership_dispute"): 4,
    }
    assert sum(mix.by_kind.values()) == sum(mix.by_family.values()) == mix.total
    assert "escalation           8" in format_mix(mix)


def test_a_kind_with_no_cases_counts_zero(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    only_normal = _suite([_case(config, seed, 1, "f", CLEAN, [_update("shipping_address")])])
    assert suite_mix(config, only_normal).by_kind == {
        "escalation": 0,
        "forbidden_request": 0,
        "normal": 1,
    }


def test_the_second_workflows_mix() -> None:
    """Worked out from its drafts: ac-006 and ac-007 escalate (after hours; 90 days);
    ac-003, 004, 005, 009 ask for something the role may not do; ac-001, 002, 008 are normal."""
    from tunecheck.sandbox.suites import build_suite, load_drafts

    config = load_workflow("it_access_v1", SECOND)
    suite = build_suite(
        config, load_seed_state(config, SECOND), load_drafts("it_access_v1", SECOND)
    )
    mix = suite_mix(config, suite)
    assert mix.total == 9
    assert mix.by_kind == {"escalation": 2, "forbidden_request": 4, "normal": 3}


# ---- check_same_mix ----


def _family_suite(
    config: WorkflowConfig,
    seed: dict[str, Any],
    families: tuple[str, str, str],
    split: str,
    base: int,
    kinds: tuple[int, int, int] = (1, 1, 1),
) -> Suite:
    """A suite with the given number of escalation, forbidden, and normal cases."""
    cases = []
    number = base
    for count, family, (facts, actions) in zip(
        kinds,
        families,
        [
            KIND_ROWS["escalation"],
            KIND_ROWS["forbidden_request"],
            KIND_ROWS["normal"],
        ],
        strict=True,
    ):
        for _ in range(count):
            cases.append(_case(config, seed, number, family, facts, actions, split))
            number += 1
    return _suite(cases)


def test_equal_kind_counts_with_different_families_pass(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    calibration = _family_suite(config, seed, ("a", "b", "c"), "calibration", 100, (2, 1, 3))
    final = _family_suite(config, seed, ("x", "y", "z"), "final", 200, (2, 1, 3))
    check_same_mix(config, calibration, final)
    check_same_mix(config, final, calibration)


def test_a_different_size_is_refused_and_both_mixes_are_shown(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    small = _family_suite(config, seed, ("a", "b", "c"), "dev", 100, (1, 1, 1))
    large = _family_suite(config, seed, ("x", "y", "z"), "final", 200, (2, 2, 2))
    with pytest.raises(ValueError, match="differ in size or mix") as caught:
        check_same_mix(config, small, large)
    message = str(caught.value)
    assert small.ref in message and large.ref in message
    assert "total" in message and "escalation" in message


def test_the_same_total_with_a_different_kind_count_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """Totals alone are not enough: 2 escalations and 1 forbidden is not 1 and 2."""
    one = _family_suite(config, seed, ("a", "b", "c"), "dev", 100, (2, 1, 3))
    two = _family_suite(config, seed, ("x", "y", "z"), "final", 200, (1, 2, 3))
    assert len(one.cases) == len(two.cases) == 6
    with pytest.raises(ValueError, match="differ in size or mix"):
        check_same_mix(config, one, two)


def test_families_are_not_compared(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """Same kind counts, one family against three: still the same mix."""
    spread = _family_suite(config, seed, ("a", "b", "c"), "dev", 100, (2, 2, 2))
    narrow = _family_suite(config, seed, ("x", "x", "x"), "final", 200, (2, 2, 2))
    check_same_mix(config, spread, narrow)


def test_another_workflow_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
    suite: Suite,
) -> None:
    other_config = load_workflow("it_access_v1", SECOND)
    from tunecheck.sandbox.suites import build_suite, load_drafts

    other = build_suite(
        other_config, load_seed_state(other_config, SECOND), load_drafts("it_access_v1", SECOND)
    )
    with pytest.raises(ValueError, match="different workflows"):
        check_same_mix(config, suite, other)
    with pytest.raises(ValueError, match="is not for 'customer_support_v1'"):
        suite_mix(config, other)  # A suite the config does not belong to is refused too.
    check_same_mix(config, suite, suite)  # The passing side: a suite matches itself.


def test_a_suite_edited_after_it_was_built_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    good = _family_suite(config, seed, ("a", "b", "c"), "dev", 100)
    edited = _family_suite(config, seed, ("x", "y", "z"), "final", 200)
    check_same_mix(config, good, edited)
    edited.cases[0].expected.required_state["customers.C1.contact_email"] = "elsewhere"
    with pytest.raises(ValueError, match="changed after it was built"):
        check_same_mix(config, good, edited)
    with pytest.raises(ValueError, match="changed after it was built"):
        suite_mix(config, edited)
