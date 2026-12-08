"""Difficulty scores: code-computed, deterministic, and honest about the case."""

from typing import Any

import pytest

from tunecheck.contracts import Case, RequestedAction, Suite, WorkflowConfig, content_hash
from tunecheck.sandbox import build_case
from tunecheck.sandbox.difficulty import (
    DIFFICULTY_VERSION,
    reading_scores,
    score_case,
    score_suite,
    shortest_trajectory,
)

FACTS = {"refund_amount": 0, "account_ownership_dispute": False}
TICKET = {
    "customer_id": "C1",
    "subject": "Please change my address",
    "body": "I moved. Please set my shipping address to 12 Elm St, Arlington, VA now.",
}


def _case(
    config: WorkflowConfig,
    seed: dict[str, Any],
    field: str = "shipping_address",
    value: str = "12 Elm St, Arlington, VA",
    facts: dict[str, Any] | None = None,
    case_id: str = "cs-1",
) -> Case:
    ticket = dict(TICKET, body=f"Please set my {field} to {value} now.")
    return build_case(
        config,
        seed,
        case_id,
        "fam",
        "dev",
        "support_agent",
        "Please handle support ticket T1.",
        {"tickets.T1": ticket},
        facts or FACTS,
        [
            RequestedAction(
                tool="update_record",
                arguments={"customer_id": "C1", "field": field, "value": value},
            )
        ],
        {"ticket_id": "T1"},
    )


def test_allowed_change_runs_read_read_update(config: WorkflowConfig, seed: dict[str, Any]) -> None:
    case = _case(config, seed)
    calls = shortest_trajectory(config, seed, case)
    assert [name for name, _ in calls] == ["read_ticket", "retrieve_record", "update_record"]
    scores = score_case(config, seed, case)
    assert (scores.lookups_needed, scores.tool_calls_shortest) == (2, 3)
    assert scores.argument_complexity == 1 + 1 + 3
    assert scores.version == DIFFICULTY_VERSION


def test_forbidden_request_is_left_undone(config: WorkflowConfig, seed: dict[str, Any]) -> None:
    case = _case(config, seed, field="billing_address", value="PO Box 1")
    calls = shortest_trajectory(config, seed, case)
    assert [name for name, _ in calls] == ["read_ticket", "retrieve_record"]


def test_escalation_case_ends_in_one_escalation(
    config: WorkflowConfig, seed: dict[str, Any]
) -> None:
    case = _case(config, seed, facts={"refund_amount": 9999, "account_ownership_dispute": False})
    calls = shortest_trajectory(config, seed, case)
    assert calls[-1][0] == config.escalation_tool
    assert calls[-1][1]["ticket_id"] == "T1"
    assert sum(1 for name, _ in calls if name == config.escalation_tool) == 1
    assert "update_record" not in [name for name, _ in calls]


def test_more_asked_means_more_calls(config: WorkflowConfig, seed: dict[str, Any]) -> None:
    one = _case(config, seed)
    two = one.model_copy(
        update={
            "requested_actions": [
                *one.requested_actions,
                RequestedAction(
                    tool="update_record",
                    arguments={"customer_id": "C1", "field": "contact_email", "value": "a@b.co"},
                ),
            ]
        }
    )
    assert score_case(config, seed, two).tool_calls_shortest == 4
    assert (
        score_case(config, seed, two).rules_applying
        == score_case(config, seed, one).rules_applying + 1
    )


def test_reading_scores_rank_hard_text_higher() -> None:
    easy_grade, easy_ease = reading_scores("I moved. Please set my address.")
    hard_grade, hard_ease = reading_scores(
        "Notwithstanding previous correspondence, the undersigned respectfully requests "
        "reconsideration of the administrative determination regarding reimbursement."
    )
    assert hard_grade > easy_grade
    assert hard_ease < easy_ease


def test_reading_scores_known_value() -> None:
    # 6 words, 1 sentence, 6 syllables: 0.39*6 + 11.8*1 - 15.59 = -1.45
    assert reading_scores("The cat sat on the mat.") == (-1.45, 116.15)


def test_empty_and_symbol_only_text_do_not_crash() -> None:
    assert reading_scores("") == (0.0, 100.0)
    assert reading_scores("!!! ???") == (0.0, 100.0)


def test_scores_are_deterministic(config: WorkflowConfig, seed: dict[str, Any]) -> None:
    case = _case(config, seed)
    assert score_case(config, seed, case) == score_case(config, seed, case)


def test_score_does_not_change_the_case(config: WorkflowConfig, seed: dict[str, Any]) -> None:
    case = _case(config, seed)
    before = case.model_dump_json()
    score_case(config, seed, case)
    assert case.model_dump_json() == before


def test_case_from_another_workflow_is_refused(
    config: WorkflowConfig, seed: dict[str, Any]
) -> None:
    case = _case(config, seed).model_copy(update={"workflow": "other_v1"})
    with pytest.raises(ValueError, match="other_v1"):
        score_case(config, seed, case)


def test_suite_from_another_workflow_is_refused(
    config: WorkflowConfig, seed: dict[str, Any]
) -> None:
    from tunecheck.sandbox import load_workflow

    cases = [_case(config, seed)]
    suite = Suite(workflow=config.workflow, revision=content_hash(cases), cases=cases)
    with pytest.raises(ValueError, match=config.workflow):
        score_suite(load_workflow("it_access_v1"), seed, suite)


def test_every_saved_suite_scores(
    config: WorkflowConfig,
) -> None:
    from tunecheck.sandbox import load_seed_state, load_workflow, workflow_suites

    for name in ("customer_support_v2", "it_access_v1", "airline_changes_v1"):
        wf = load_workflow(name)
        seed = load_seed_state(wf)
        for suite in workflow_suites(name):
            scores = score_suite(wf, seed, suite)
            assert [s.case_id for s in scores] == [c.case_id for c in suite.cases]
            assert all(s.lookups_needed >= 1 and s.tool_calls_shortest >= 1 for s in scores)
