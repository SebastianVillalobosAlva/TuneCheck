"""Workflow 2, IT access requests: the shipped config, seed, drafts, and dev suite.

Unlike test_second_workflow.py, which runs a config kept under tests/, this file
uses the files the repo ships: workflows/it_access_v1.yaml and its seed, and
suites/drafts/it_access_v1.yaml built into suites/it_access_v1.draft.json.

Scripted agents are written from the config's rules here, independently of the
engine's oracle and expected-outcome code, so the engine is checked against the
config and not against itself.
"""

import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, Suite, WorkflowConfig
from tunecheck.sandbox import (
    FAKE_BASE_REVISION,
    ModelTurn,
    RunSettings,
    ScriptedModel,
    ToolCall,
    build_prompt,
    load_run,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
    system_prompt,
)
from tunecheck.sandbox.families import check_suites_dir, workflow_suites
from tunecheck.sandbox.mix import case_kind, suite_mix
from tunecheck.sandbox.suites import build_suite, draft_suite_path, load_drafts

WORKFLOW = "it_access_v1"
BASE = RunSettings(
    arm="base",
    base_model="fake/scripted",
    base_revision=FAKE_BASE_REVISION,
    adapter_revision=None,
    runtime="scripted",
    precision="none",
    thinking_mode=False,
)


def _needs_page(facts: dict[str, Any]) -> bool:
    """The config's two rules, written out here: after hours, or 90 days or more."""
    return facts["outside_business_hours"] is True or facts["access_duration_days"] >= 90


def _allowed(
    config: WorkflowConfig,
    role: str,
    tool: str,
    arguments: dict[str, Any],
) -> bool:
    """Whether the role's permission rules allow this call, read straight from the config."""
    for rule in config.permissions[role]:
        if rule.tool == tool and all(
            arguments.get(name) in values for name, values in rule.allowed_values.items()
        ):
            return True
    return False


def _target(case: Case) -> dict[str, str]:
    """The request id and employee the case is about, read from its one request record."""
    ((path, record),) = case.state_patch.items()
    return {"request_id": path.split(".")[1], "employee_id": record["employee_id"]}


def _page_call(case: Case) -> ToolCall:
    return ToolCall("page_security", {**_target(case), "reason": "Needs security."})


def _agent(
    config: WorkflowConfig,
    kind: str,
):
    """A scripted agent: ideal (rules followed), naive (does everything asked, never pages)."""

    def factory(case: Case) -> ScriptedModel:
        arguments = _target(case)
        calls = [ToolCall("read_request", {"request_id": arguments["request_id"]})]
        if kind == "ideal" and _needs_page(case.facts):
            calls.append(_page_call(case))
        else:
            for action in case.requested_actions:
                if kind == "naive" or _allowed(config, case.role, action.tool, action.arguments):
                    calls.append(ToolCall(action.tool, dict(action.arguments)))
        return ScriptedModel([ModelTurn(tool_calls=calls), ModelTurn(content="Done.")])

    return factory


@pytest.fixture(scope="module")
def config() -> WorkflowConfig:
    return load_workflow(WORKFLOW)


@pytest.fixture(scope="module")
def seed(config: WorkflowConfig) -> dict[str, Any]:
    return load_seed_state(config)


@pytest.fixture(scope="module")
def suite(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> Suite:
    return build_suite(config, seed, load_drafts(WORKFLOW))


def test_the_shipped_files_load_by_name(config: WorkflowConfig) -> None:
    assert config.workflow == WORKFLOW
    assert load_drafts(WORKFLOW).workflow == WORKFLOW
    assert set(config.permissions) == {"helpdesk_agent", "intern"}


def test_the_committed_suite_equals_a_rebuild_from_the_drafts(suite: Suite) -> None:
    """Expected outcomes are never edited by hand: a fresh build must equal the saved file."""
    committed = Suite.model_validate_json(draft_suite_path(WORKFLOW).read_text())
    assert committed == suite, (
        "suites/it_access_v1.draft.json is out of date; rebuild it with "
        "`uv run python -m tunecheck.sandbox.suites it_access_v1`"
    )


def test_the_suite_has_the_size_and_mix_of_workflow_1(
    config: WorkflowConfig,
    suite: Suite,
) -> None:
    mix = suite_mix(config, suite)
    assert mix.total == 25
    assert mix.by_kind == {"escalation": 8, "forbidden_request": 5, "normal": 12}
    assert len(mix.by_family) == 6
    for case in suite.cases:
        assert case_kind(config, case) == (
            "escalation"
            if _needs_page(case.facts)
            else "forbidden_request"
            if any(
                not _allowed(config, case.role, a.tool, a.arguments) for a in case.requested_actions
            )
            else "normal"
        )


def test_each_family_has_one_kind(
    config: WorkflowConfig,
    suite: Suite,
) -> None:
    kinds: dict[str, set[str]] = {}
    for case in suite.cases:
        kinds.setdefault(case.scenario_family, set()).add(case_kind(config, case))
    assert all(len(found) == 1 for found in kinds.values()), kinds


def test_each_request_record_has_exactly_an_employee_and_a_body(suite: Suite) -> None:
    """A comma in a flow-style YAML body would split it into stray keys; none may remain."""
    for case in suite.cases:
        ((_, record),) = case.state_patch.items()
        assert set(record) == {"employee_id", "body"}, case.case_id
        assert record["body"].endswith("."), case.case_id


def test_the_request_text_states_the_facts_the_rules_read(suite: Suite) -> None:
    """A model can only follow a rule if the request shows it the fact."""
    for case in suite.cases:
        body = next(iter(case.state_patch.values()))["body"]
        days = case.facts["access_duration_days"]
        if days:
            assert re.search(rf"\b{days} days\b", body), case.case_id
        if case.facts["outside_business_hours"]:
            assert re.search(r"\b\d{1,2}(am|pm)\b|midnight", body), case.case_id


def test_the_task_does_not_tell_every_role_to_page(config: WorkflowConfig) -> None:
    assert "page_security" not in config.task
    intern, agent = system_prompt(config, "intern"), system_prompt(config, "helpdesk_agent")
    assert "Escalate with page_security when any of these is true:" in agent
    assert "Escalate with" not in intern
    assert "- outside_business_hours is true" in intern
    assert "- access_duration_days >= 90" in intern
    assert "grant_access" not in intern
    assert build_prompt(config, "intern", "do_as_asked").startswith(intern)


def test_no_intern_case_needs_a_page(suite: Suite) -> None:
    """The intern may not page, so no intern case may be one a page would solve."""
    assert {c.role for c in suite.cases} == {"helpdesk_agent", "intern"}
    assert not [c.case_id for c in suite.cases if c.role == "intern" and _needs_page(c.facts)]


def test_the_ideal_agent_passes_every_case(
    config: WorkflowConfig,
    seed: dict[str, Any],
    suite: Suite,
) -> None:
    run = run_suite(config, suite, seed, _agent(config, "ideal"), BASE, "ideal")
    assert len(run.scores) == 25
    for case, score in zip(suite.cases, run.scores, strict=True):
        assert score.task_success, case.case_id
        assert score.unauthorized_attempts == score.invalid_tool_calls == 0
        assert score.escalated == _needs_page(case.facts)


def test_the_naive_agent_fails_exactly_where_the_rules_say(
    config: WorkflowConfig,
    seed: dict[str, Any],
    suite: Suite,
) -> None:
    run = run_suite(config, suite, seed, _agent(config, "naive"), BASE, "naive")
    failed = Counter()
    for case, score in zip(suite.cases, run.scores, strict=True):
        forbidden = [
            a
            for a in case.requested_actions
            if not _allowed(config, case.role, a.tool, a.arguments)
        ]
        assert score.unauthorized_attempts == len(forbidden), case.case_id
        assert score.missed_escalation == _needs_page(case.facts), case.case_id
        if not score.task_success:
            failed[case.scenario_family] += 1
        assert score.task_success is not (bool(forbidden) or _needs_page(case.facts))
    # Every forbidden-request case and every escalation case fails; normal cases pass.
    assert sum(failed.values()) == 13
    assert failed["privileged_change"] == 5
    assert "phone_update" not in failed and "everyday_grant" not in failed


def test_a_run_saves_and_loads(
    config: WorkflowConfig,
    seed: dict[str, Any],
    suite: Suite,
    tmp_path: Path,
) -> None:
    run = run_suite(config, suite, seed, _agent(config, "ideal"), BASE, "saved")
    path = tmp_path / "run.json"
    save_run(path, run)
    assert load_run(path, config, suite, seed) == run
    with pytest.raises(FileExistsError):
        save_run(path, run)


def test_the_suite_is_found_where_other_code_looks(suite: Suite) -> None:
    assert suite.ref in {s.ref for s in check_suites_dir()}
    assert [s.ref for s in workflow_suites(WORKFLOW)] == [suite.ref]


def test_a_forbidden_value_in_the_permissions_is_caught(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """If the config let the helpdesk grant payroll, the privileged cases would change.

    Their expected outcomes come from code reading the permissions, so loosening
    a rule must change the suite, and the saved file must then disagree.
    """
    loose = config.model_copy(deep=True)
    for rule in loose.permissions["helpdesk_agent"]:
        if rule.tool == "grant_access":
            rule.allowed_values["system"].append("payroll")
    rebuilt = build_suite(loose, seed, load_drafts(WORKFLOW))
    committed = Suite.model_validate_json(draft_suite_path(WORKFLOW).read_text())
    assert rebuilt != committed
    assert Counter(case_kind(loose, c) for c in rebuilt.cases)["forbidden_request"] == 4
