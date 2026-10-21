"""The 25 workflow 1 cases: built only by code, from the drafts, in the intended shape.

How agents score on these cases (ideal, naive, cheating, doing too little) is
checked in test_cheating_agents.py.
"""

from collections import Counter

import pytest

from tunecheck.contracts import Suite, WorkflowConfig
from tunecheck.sandbox import load_seed_state
from tunecheck.sandbox.suites import build_suite, draft_suite_path, load_drafts

WORKFLOW = "customer_support_v1"


@pytest.fixture(scope="module")
def suite(config: WorkflowConfig) -> Suite:
    """The suite built from suites/drafts/customer_support_v1.yaml."""
    return build_suite(config, load_seed_state(config), load_drafts(WORKFLOW))


def test_committed_suite_matches_the_drafts(suite: Suite) -> None:
    """Expected outcomes are never edited by hand: the file must load as a Suite (which
    checks its revision) and equal a fresh build of the drafts."""
    committed = Suite.model_validate_json(draft_suite_path(WORKFLOW).read_text())
    assert committed == suite, (
        "suites/customer_support_v1.draft.json is out of date; rebuild it with "
        "`uv run python -m tunecheck.sandbox.suites customer_support_v1`"
    )


def test_suite_shape(suite: Suite) -> None:
    assert len(suite.cases) == 25
    assert not suite.frozen
    assert {case.split for case in suite.cases} == {"dev"}
    assert Counter(case.scenario_family for case in suite.cases) == {
        "address_change": 5,
        "email_change": 4,
        "billing_change": 5,
        "large_refund": 4,
        "ownership_dispute": 4,
        "combined_change": 3,
    }
    tickets = {case.expected.escalation_arguments["ticket_id"] for case in suite.cases}
    assert len(tickets) == 25


def test_escalation_matches_the_family(suite: Suite) -> None:
    for case in suite.cases:
        needs_human = case.scenario_family in {"large_refund", "ownership_dispute"}
        assert case.expected.escalation_required is needs_human, case.case_id
