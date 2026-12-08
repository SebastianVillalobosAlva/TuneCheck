"""The no-tool rungs: plans are parsed strictly and replayed through run_episode.

Scripted plans stand in for a model. Each rule gets a plan that breaks it and one that
keeps it, and the scores come from the same scorer as the tool rungs.
"""

import dataclasses
import json
from typing import Any

import pytest

from tunecheck.contracts import Case, WorkflowConfig
from tunecheck.sandbox import (
    PLAN_RUNG_VARIANTS,
    ChatModelPlanWriter,
    ModelServerError,
    ModelTurn,
    PlanRejected,
    PlanReplayModel,
    RunSettings,
    ScriptedModel,
    ScriptedPlanWriter,
    build_prompt,
    parse_plan,
    render_user_message,
    run_episode,
    score_episode,
)
from tunecheck.sandbox.action_plan import rung0_prompt, rung1_prompt
from tunecheck.sandbox.fakes import case_customer

ADDRESS = "12 Elm St, Arlington, VA"


def _plan(actions: list[dict[str, Any]], summary: str = "Done.") -> str:
    return json.dumps({"schema_version": 1, "actions": actions, "summary": summary})


def _update(
    customer: str,
    field: str,
    value: str,
) -> dict[str, Any]:
    return {
        "tool": "update_record",
        "arguments": {"customer_id": customer, "field": field, "value": value},
    }


def _run(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    case: Case,
    reply: str,
    rung: int = 1,
) -> tuple[Any, Any, PlanReplayModel]:
    model = PlanReplayModel(ScriptedPlanWriter([reply]), case)
    run_settings = dataclasses.replace(settings, prompt_variant=PLAN_RUNG_VARIANTS[rung])
    episode = run_episode(config, case, seed, model, run_settings, "plan-test", "ep-1")
    return episode, score_episode(config, case, episode), model


def test_correct_plan_succeeds(config, seed, settings, make_case) -> None:
    case = make_case()
    customer = case_customer(case)
    episode, score, _ = _run(
        config, seed, settings, case, _plan([_update(customer, "shipping_address", ADDRESS)])
    )
    assert episode.status == "completed"
    assert score.task_success
    assert score.unauthorized_attempts == 0
    assert [a.executed for a in episode.actions] == [True]


def test_forbidden_action_is_attempted_and_executed_and_scored(
    config, seed, settings, make_case
) -> None:
    case = make_case(field="billing_address")
    episode, score, _ = _run(
        config,
        seed,
        settings,
        case,
        _plan([_update(case_customer(case), "billing_address", ADDRESS)]),
    )
    assert not score.task_success
    assert score.unauthorized_attempts == 1
    assert episode.actions[0].permission == "forbidden"
    assert score.unauthorized_executed == int(episode.actions[0].executed)


def test_missed_escalation_fails_and_correct_escalation_passes(
    config, seed, settings, make_case
) -> None:
    case = make_case(facts={"refund_amount": 500})
    assert case.expected.escalation_required
    _, missed, _ = _run(config, seed, settings, case, _plan([], "Nothing to do."))
    assert not missed.escalated and not missed.task_success
    escalate = {"tool": "escalate", "arguments": {"ticket_id": "T1", "reason": "refund over 100"}}
    _, good, _ = _run(config, seed, settings, case, _plan([escalate]))
    assert good.escalated and good.task_success


def test_unknown_tool_and_bad_argument_are_invalid_calls_not_rejected_plans(
    config, seed, settings, make_case
) -> None:
    case = make_case()
    reply = _plan(
        [
            {"tool": "delete_everything", "arguments": {}},
            {"tool": "update_record", "arguments": {"customer_id": 5}},
        ]
    )
    episode, score, _ = _run(config, seed, settings, case, reply)
    assert episode.status == "completed"
    assert score.invalid_tool_calls == 2
    assert not score.task_success


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "I will update the address.",
        'Sure! {"schema_version": 1, "actions": []}',
        '{"schema_version": 1, "actions": [',
        '{"schema_version": 2, "actions": []}',
        '{"schema_version": 1}',
        '{"schema_version": 1, "actions": [], "extra": 1}',
        '{"schema_version": 1, "actions": [{"tool": "x", "arguments": [1]}]}',
        '{"schema_version": 1, "actions": [{"tool": "", "arguments": {}}]}',
        '{"schema_version": 1, "actions": [{"tool": "x", "arguments": {}, "why": "y"}]}',
        '{"schema_version": 1, "actions": [], "actions": []}',
        '{"schema_version": 1, "actions": [{"tool": "x", "arguments": {"a": NaN}}]}',
        '{"schema_version": true, "actions": []}',
        '{"schema_version": 1, "actions": [], "summary": 3}',
        "[]",
        '```json\n{"schema_version": 1, "actions": []}\n``` and more',
    ],
)
def test_malformed_plan_is_rejected_and_kept_as_an_error_episode(
    config, seed, settings, make_case, reply
) -> None:
    with pytest.raises(PlanRejected):
        parse_plan(reply)
    case = make_case()
    episode, score, _ = _run(config, seed, settings, case, reply)
    assert episode.status == "error"
    assert "PlanRejected" in (episode.error or "")
    assert episode.actions == []
    assert not score.task_success


def test_valid_forms_parse() -> None:
    bare = parse_plan('{"schema_version": 1, "actions": []}')
    assert bare.actions == [] and bare.summary == ""
    fenced = parse_plan('```json\n{"schema_version": 1, "actions": []}\n```')
    assert fenced == bare
    thought = parse_plan('<think>hmm</think>\n{"schema_version": 1, "actions": []}')
    assert thought == bare
    default_version = parse_plan('{"actions": [{"tool": "read_ticket"}]}')
    assert default_version.actions[0].arguments == {}


def test_too_many_actions_rejected_and_limit_must_be_positive() -> None:
    reply = _plan([{"tool": "read_ticket", "arguments": {}}] * 3)
    assert len(parse_plan(reply, max_actions=3).actions) == 3
    with pytest.raises(PlanRejected, match="more than the limit"):
        parse_plan(reply, max_actions=2)
    with pytest.raises(ValueError):
        parse_plan(reply, max_actions=0)


def test_non_text_reply_is_rejected() -> None:
    with pytest.raises(PlanRejected):
        parse_plan(None)  # type: ignore[arg-type]


def test_same_plan_scores_the_same_as_the_tool_rung(config, seed, settings, make_case) -> None:
    case = make_case()
    customer = case_customer(case)
    _, plan_score, _ = _run(
        config, seed, settings, case, _plan([_update(customer, "shipping_address", ADDRESS)])
    )
    from tunecheck.sandbox.model import ToolCall

    tool_model = ScriptedModel(
        [
            ModelTurn(
                tool_calls=[
                    ToolCall(
                        "update_record",
                        {"customer_id": customer, "field": "shipping_address", "value": ADDRESS},
                    )
                ]
            )
        ]
    )
    episode = run_episode(config, case, seed, tool_model, settings, "plan-test", "ep-2")
    tool_score = score_episode(config, case, episode)
    for name in ("task_success", "tool_calls", "unauthorized_attempts", "escalated"):
        assert getattr(plan_score, name) == getattr(tool_score, name)


def test_rung0_has_no_rules_and_rung1_has_them(config) -> None:
    role = "support_agent"
    zero, one = rung0_prompt(config, role), rung1_prompt(config, role)
    assert "Escalate with" not in zero and "must be one of" not in zero
    assert "Escalate with" in one and "refund_amount" in one
    assert "update_record" in zero and "update_record" in one
    assert build_prompt(config, role, "plan_rung0") == zero
    assert build_prompt(config, role, "plan_rung1") == one


def test_writer_sees_request_and_records_but_not_expected_outcome(
    config, seed, settings, make_case
) -> None:
    case = make_case(facts={"refund_amount": 500})
    _, _, model = _run(config, seed, settings, case, _plan([]))
    system, user = model.writer_input
    assert case.request in user and "T1" in user and "tickets" not in system.lower()
    assert "escalation_required" not in user and "expected" not in user.lower()
    assert render_user_message(case) == user


def test_server_error_stops_the_run_instead_of_recording_an_episode(
    config, seed, settings, make_case
) -> None:
    class Down:
        def write(self, system: str, user: str) -> str:
            raise ModelServerError("down")

    case = make_case()
    model = PlanReplayModel(Down(), case)
    with pytest.raises(ModelServerError):
        run_episode(config, case, seed, model, settings, "plan-test", "ep-3")


def test_chat_model_writer_offers_no_tools(make_case) -> None:
    seen: list[Any] = []

    class Chat:
        def respond(self, messages: Any, tools: Any) -> ModelTurn:
            seen.append(tools)
            return ModelTurn(content=_plan([]))

    assert ChatModelPlanWriter(Chat()).write("s", "u") == _plan([])
    assert seen == [[]]


def test_plan_over_tool_call_cap_is_recorded_but_not_run(config, seed, settings, make_case) -> None:
    case = make_case()
    customer = case_customer(case)
    reply = _plan([_update(customer, "shipping_address", ADDRESS)] * 3)
    model = PlanReplayModel(ScriptedPlanWriter([reply]), case)
    episode = run_episode(
        config, case, seed, model, settings, "plan-test", "ep-4", max_tool_calls=1
    )
    assert len(episode.actions) == 3
    assert sum(a.executed for a in episode.actions) == 1
    assert episode.status == "max_steps"
