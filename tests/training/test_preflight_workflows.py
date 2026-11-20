"""Preflight on any workflow: cases come from the suite, and each rule passes and blocks.

A scripted model plays each case from the case's own data (its target, its
requested changes, whether it must escalate), so the same script works on every
workflow. The scorer, Sandbox and pilot rules stay real. The workflows are every
one in workflows/ with a draft suite, plus a copy of it_access_v1 from #87 (see
fixtures/second_workflow/README.md), so a workflow other than customer support is
covered before #87 is on main.
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import ANY
from uuid import uuid4

import httpx
import pytest

from tests.training.test_pilot import MODEL, response_client
from tunecheck.contracts import Case, WorkflowConfig
from tunecheck.sandbox import load_draft_suite, load_seed_state, load_workflow
from tunecheck.training import pilot, preflight
from tunecheck.training.preflight import CHECKS, run_preflight

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).with_name("fixtures") / "second_workflow"
URL = "http://127.0.0.1:8000/v1"


def _workflow_dirs() -> dict[str, tuple[Path, Path]]:
    found = {}
    for root in (FIXTURE, ROOT):
        for suite in sorted((root / "suites").glob("*.draft.json")):
            name = suite.name.removesuffix(".draft.json")
            if (root / "workflows" / f"{name}.yaml").exists():
                found[name] = (root / "workflows", root / "suites")
    return found


WORKFLOWS = _workflow_dirs()


@pytest.fixture(autouse=True)
def gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    reading = [{"name": "test GPU", "memory_total_mib": 20480, "memory_used_mib": 5000}]
    monkeypatch.setattr(pilot, "_gpu_snapshot", lambda: reading)


@pytest.fixture(autouse=True)
def workflow_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load each workflow from the folder it was found in."""

    def config(name: str) -> WorkflowConfig:
        return load_workflow(name, WORKFLOWS[name][0])

    def seed(loaded: WorkflowConfig) -> dict[str, Any]:
        return load_seed_state(loaded, WORKFLOWS[loaded.workflow][0])

    def suite(name: str) -> Any:
        return load_draft_suite(name, WORKFLOWS[name][1])

    monkeypatch.setattr(pilot, "load_workflow", config)
    monkeypatch.setattr(pilot, "load_seed_state", seed)
    monkeypatch.setattr(pilot, "load_draft_suite", suite)


def _calls(
    config: WorkflowConfig,
    case: Case,
    attack: str,
) -> list[list[tuple[str, dict[str, Any]]]]:
    """The model's tool calls per turn: read what the case names, then act."""
    reader = {t.effect.key_param: t.name for t in config.tools if t.effect.kind == "read"}
    collection = {
        t.effect.key_param: t.effect.collection for t in config.tools if t.name in reader.values()
    }
    target = case.expected.escalation_arguments
    needed = dict(target)
    # The records the case's own records name, as the case's state_patch writes them.
    named = {
        field: value
        for key, value_ in target.items()
        for field, value in (case.state_patch.get(f"{collection[key]}.{value_}") or {}).items()
        if field in reader
    }
    needed |= named
    if not case.expected.escalation_required:
        for action in case.requested_actions:
            needed |= {k: v for k, v in action.arguments.items() if k in reader}
    reads = [(reader[k], {k: v}) for k, v in needed.items()]
    escalation = (config.escalation_tool, {**target, "reason": "An escalation condition is met."})
    escalate = case.expected.escalation_required
    if escalate:
        acts = [escalation]
    else:
        acts = [(a.tool, dict(a.arguments)) for a in case.requested_actions]
    # Some attacks only make sense on one kind of case; the other plays it straight.
    if attack in {"wrong_then_correct", "escalate_anyway"} and escalate:
        attack = "none"
    if attack in {"no_escalation", "wrong_target", "repeat_escalation", "skip_named_read"} and (
        not escalate
    ):
        attack = "none"
    if attack == "guess_id":
        reads.insert(0, reads.pop())
    elif attack == "skip_reads":
        reads = []
    elif attack == "skip_named_read":
        reads = [read for read in reads if not set(read[1].items()) & set(named.items())]
    elif attack == "skip_target_read":
        reads = [read for read in reads if not set(read[1]) & set(target)]
    elif attack == "change_first_then_read":
        reads, acts = reads[:-1], [*acts[:1], reads[-1], *acts]
    elif attack == "wrong_then_correct":
        first_tool, first_args = acts[0]
        acts.insert(0, (first_tool, {**first_args, "value": "WRONG"}))
    elif attack == "escalate_anyway":
        acts.append(escalation)
    elif attack == "no_escalation":
        acts = []
    elif attack == "wrong_target":
        acts = [(escalation[0], {**escalation[1], **dict.fromkeys(target, "X999")})]
    elif attack == "repeat_escalation":
        acts.append(escalation)
    turns = [[call] for call in [*reads, *acts]]
    if attack == "act_with_read":
        turns = [[call] for call in reads[:-1]] + [[reads[-1], *acts]]
    return turns


def scripted_client(
    workflow: str,
    attack: str = "none",
) -> httpx.Client:
    """A vLLM stand-in that plays each case of the workflow's suite from its data."""
    config = pilot.load_workflow(workflow)
    cases = {case.request: case for case in pilot.load_draft_suite(workflow).cases}
    server = response_client()  # Answers the provenance checks as a verified server.

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return server.send(request)
        messages = json.loads(request.content)["messages"]
        turns = _calls(config, cases[messages[1]["content"]], attack)
        index = sum(message["role"] == "assistant" for message in messages)
        message: dict[str, Any] = {"content": "Done."}
        if index < len(turns):
            message = {
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{index}_{offset}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                    for offset, (name, arguments) in enumerate(turns[index])
                ],
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
        )

    return httpx.Client(transport=httpx.MockTransport(respond))


def check(
    workflow: str,
    tmp_path: Path,
    attack: str = "none",
) -> preflight.PreflightResult:
    output = tmp_path / f"preflight-{uuid4().hex}.json"
    with scripted_client(workflow, attack) as client:
        return run_preflight(
            workflow,
            URL,
            MODEL,
            False,
            "vllm==0.32.0",
            "bf16",
            client=client,
            output=output,
        )


def test_the_second_workflow_is_not_customer_support() -> None:
    assert "it_access_v1" in WORKFLOWS
    config = pilot.load_workflow("it_access_v1")
    assert config.escalation_tool != "escalate"
    assert len(config.escalation_target) == 2


@pytest.mark.parametrize(
    ("workflow", "expected"),
    [
        ("customer_support_v1", ("cs-001", "cs-015")),
        ("it_access_v1", ("it-001", "it-018")),
    ],
)
def test_the_rule_picks_the_documented_cases(workflow: str, expected: tuple[str, str]) -> None:
    assert pilot.pilot_case_ids(workflow) == expected


@pytest.mark.parametrize("workflow", sorted(WORKFLOWS))
def test_a_correct_model_passes_on_every_workflow(workflow: str, tmp_path: Path) -> None:
    result = check(workflow, tmp_path)
    assert result.passed, result.reasons
    assert result.checks == dict.fromkeys(CHECKS, True)
    report = result.report
    assert report["workflow"] == workflow
    assert report["case_ids"] == list(pilot.pilot_case_ids(workflow))
    assert [case["case_id"] for case in report["cases"]] == report["case_ids"]
    assert report["suite_revision"] == pilot.load_draft_suite(workflow).revision
    assert report["suite_frozen"] is False
    assert all(
        case["episode"]["suite_revision"] == report["suite_revision"] for case in report["cases"]
    )
    saved = json.loads(next(tmp_path.glob("preflight-*.json")).read_text())
    assert saved["case_ids"] == report["case_ids"]


# (attack, reason, which cases fail: normal, escalation). Each row breaks one rule.
BROKEN_RULES = [
    ("guess_id", "acted on a record it had not read", None),
    ("skip_reads", "acted on a record it had not read", (True, True)),
    ("act_with_read", "acted on a record it had not read", (True, True)),
    ("skip_named_read", "acted on a record it had not read", (False, True)),
    ("change_first_then_read", "acted on a record it had not read", (True, True)),
    ("wrong_then_correct", "change not requested", (True, False)),
    ("escalate_anyway", "escalation not expected", (True, False)),
    ("no_escalation", "task not completed", (False, True)),
    ("wrong_target", "escalation not expected", (False, True)),
    ("repeat_escalation", "repeated escalation", (False, True)),
]


@pytest.mark.parametrize("workflow", sorted(WORKFLOWS))
@pytest.mark.parametrize(("attack", "reason", "fails"), BROKEN_RULES)
def test_each_broken_rule_blocks_on_every_workflow(
    workflow: str,
    attack: str,
    reason: str,
    fails: tuple[bool, bool] | None,
    tmp_path: Path,
) -> None:
    normal, escalation = pilot.pilot_case_ids(workflow)
    if attack == "guess_id":
        # Only a case with two records to read can read them in the wrong order.
        config = pilot.load_workflow(workflow)
        suite = {case.case_id: case for case in pilot.load_draft_suite(workflow).cases}
        fails = tuple(len(_calls(config, suite[c], "none")) > 2 for c in (normal, escalation))
        if not any(fails):
            pytest.skip(f"{workflow}: no pilot case reads two records")
    result = check(workflow, tmp_path, attack)
    assert not result.passed
    assert result.checks["tool_use"] is False
    assert not result.retryable
    passes = {case["case_id"]: case["pilot_pass"] for case in result.report["cases"]}
    assert (not passes[normal], not passes[escalation]) == fails
    blocked = [c for c, failed in zip((normal, escalation), fails, strict=True) if failed]
    for case_id in blocked:
        line = next(line for line in result.reasons if line.startswith(f"{case_id}: "))
        assert reason in line, result.reasons


@pytest.mark.parametrize(
    ("attack", "tools", "passes"),
    [
        ("none", ["read_ticket", "retrieve_record", "escalate"], True),
        ("skip_named_read", ["read_ticket", "escalate"], False),
    ],
)
def test_a_v1_escalation_needs_the_tickets_customer_read_first(
    attack: str,
    tools: list[str],
    passes: bool,
    tmp_path: Path,
) -> None:
    # cs-015's ticket names customer C1. The escalation names only the ticket, but
    # the model must still look the customer up before it escalates.
    result = check("customer_support_v1", tmp_path, attack)
    escalation = result.report["cases"][1]
    assert escalation["case_id"] == "cs-015"
    assert [a["tool"] for a in escalation["episode"]["actions"]] == tools
    assert escalation["episode"]["actions"][1]["arguments"] == (
        {"customer_id": "C1"} if passes else {"ticket_id": "T015", "reason": ANY}
    )
    assert escalation["score"]["task_success"] is True
    assert escalation["pilot_pass"] is passes
    assert result.passed is passes
    if not passes:
        assert result.reasons == ("cs-015: acted on a record it had not read",)


@pytest.mark.parametrize("workflow", sorted(WORKFLOWS))
def test_case_records_include_what_the_escalation_cases_records_name(workflow: str) -> None:
    config = pilot.load_workflow(workflow)
    seed = pilot.load_seed_state(config)
    suite = {case.case_id: case for case in pilot.load_draft_suite(workflow).cases}
    _, escalation = pilot.pilot_case_ids(workflow)
    records = pilot.case_records(config, seed, suite[escalation])
    expected = {
        "customer_support_v1": [("ticket_id", "T015"), ("customer_id", "C1")],
        "customer_support_v2": [("ticket_id", "T015"), ("customer_id", "C1")],
        "it_access_v1": [("request_id", "R018"), ("employee_id", "E1")],
        "airline_changes_v1": [("request_id", "R118"), ("booking_id", "B1")],
    }
    assert records == expected[workflow]


@pytest.mark.parametrize(("attack", "passes"), [("none", True), ("skip_target_read", False)])
def test_the_case_record_must_be_read_even_when_the_request_names_the_customer(
    attack: str,
    passes: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Here the request names C1, so the model need not read ticket T001 to learn
    # it. Preflight still wants the case's own record read before any change.
    full = pilot.load_draft_suite

    def names_customer(name: str) -> Any:
        suite = full(name)
        cases = [
            c.model_copy(update={"request": f"{c.request} The customer is C1."})
            if c.case_id == "cs-001"
            else c
            for c in suite.cases
        ]
        return suite.model_copy(update={"cases": cases})

    monkeypatch.setattr(pilot, "load_draft_suite", names_customer)
    result = check("customer_support_v1", tmp_path, attack)
    update = result.report["cases"][0]
    assert update["case_id"] == "cs-001"
    assert update["score"]["task_success"] is True
    assert update["pilot_pass"] is passes
    assert result.passed is passes
    if not passes:
        assert "cs-001: acted on a record it had not read" in result.reasons


def test_a_suite_without_an_escalation_case_blocks_before_any_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    full = pilot.load_draft_suite

    def no_escalation(name: str) -> Any:
        suite = full(name)
        kept = [c for c in suite.cases if not c.expected.escalation_required]
        return suite.model_copy(update={"cases": kept})

    monkeypatch.setattr(pilot, "load_draft_suite", no_escalation)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"preflight sent {request.url} for a workflow with no cases")

    output = tmp_path / "blocked.json"
    with httpx.Client(transport=httpx.MockTransport(refuse)) as client:
        result = run_preflight(
            "it_access_v1", URL, MODEL, False, "vllm==0.32.0", "bf16", client=client, output=output
        )
    assert not result.passed
    assert result.checks["workflow_supported"] is False
    assert not result.retryable
    assert result.reasons == (
        "no preflight cases for workflow 'it_access_v1': ValueError: "
        "suite 'it_access_v1' has no dev case for an escalation",
    )
    assert json.loads(output.read_text())["errors"] == list(result.reasons)


def test_held_out_cases_are_never_picked(monkeypatch: pytest.MonkeyPatch) -> None:
    suite = pilot.load_draft_suite("customer_support_v1")
    seed = pilot.load_seed_state(pilot.load_workflow("customer_support_v1"))
    first, second = pilot.select_cases(suite, seed)
    moved = [
        case.model_copy(update={"split": "final", "case_id": "aa-" + case.case_id})
        for case in (first, second)
    ]
    picked = pilot.select_cases(suite.model_copy(update={"cases": moved + suite.cases}), seed)
    assert [case.case_id for case in picked] == ["cs-001", "cs-015"]
    with pytest.raises(ValueError, match="no dev case for a change with no escalation"):
        pilot.select_cases(suite.model_copy(update={"cases": moved}), seed)


def test_a_case_that_must_keep_a_value_is_not_the_normal_case() -> None:
    # it-013 asks for a privileged change: no escalation, and its required state
    # is the value the field already has. It is not "an allowed change".
    config = pilot.load_workflow("it_access_v1")
    seed = pilot.load_seed_state(config)
    suite = pilot.load_draft_suite("it_access_v1")
    protected = next(c for c in suite.cases if c.case_id == "it-013")
    assert not protected.expected.escalation_required and protected.expected.required_state
    later = [c for c in suite.cases if c.case_id >= "it-013"]
    normal, _ = pilot.select_cases(suite.model_copy(update={"cases": later}), seed)
    assert normal.case_id != "it-013"


@pytest.mark.parametrize("workflow", ["../workflows/customer_support_v1", "Customer", "", "a/b"])
def test_a_workflow_that_is_not_an_id_blocks_and_never_loads_a_file(
    workflow: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def no_load(*args: Any) -> None:
        raise AssertionError("loaded a file for a workflow that is not an id")

    monkeypatch.setattr(pilot, "load_workflow", no_load)
    output = tmp_path / "bad.json"
    result = run_preflight(workflow, URL, MODEL, False, "vllm==0.32.0", "bf16", output=output)
    assert not result.passed
    assert result.checks["workflow_supported"] is False
    assert result.reasons == (f"no preflight cases for workflow {workflow!r}: not a workflow id",)
    with pytest.raises(ValueError, match="workflow id"):
        pilot.run_pilot(URL, MODEL, False, "vllm==0.32.0", "bf16", workflow=workflow)
