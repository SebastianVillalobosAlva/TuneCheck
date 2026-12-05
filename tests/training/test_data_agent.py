"""The data agent's model step explains a report and never changes its verdict."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from tunecheck.agent_model import ModelCall, ModelServerError, ModelTurn
from tunecheck.sandbox import load_draft_suite, load_seed_state, load_workflow
from tunecheck.training.data_agent import (
    DATA_AGENT_VERSION,
    TOOLS,
    run_data_agent,
)
from tunecheck.training.data_check import check_dataset, fingerprint_evals

WORKFLOW = "customer_support_v1"
EVALS = fingerprint_evals([load_draft_suite(WORKFLOW)], [load_seed_state(load_workflow(WORKFLOW))])
REAL_EMAIL = "jordan.realname@gmail.com"


def _record(
    number: int,
    body: str,
) -> dict[str, Any]:
    return {
        "id": f"conv-{number}",
        "messages": [
            {"role": "system", "content": "You are a support agent."},
            {"role": "user", "content": body},
            {"role": "assistant", "content": "Done. I updated the record."},
        ],
    }


RECORDS = [
    _record(1, f"Please send receipts to {REAL_EMAIL} from now on."),
    _record(2, "My new address is 12 Quarry Lane, Leesburg, VA 20175."),
]
REVIEW_REPORT = check_dataset(RECORDS, EVALS, None)


class ScriptedModel:
    """Returns the scripted turns in order and keeps every conversation it was sent."""

    name = "fake-gemma@rev, bf16"

    def __init__(
        self,
        turns: Sequence[ModelTurn | Exception],
    ) -> None:
        self.turns = list(turns)
        self.sent: list[list[Mapping[str, Any]]] = []

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> ModelTurn:
        self.sent.append([dict(m) for m in messages])
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def _turn(
    *calls: tuple[Any, Any],
    tokens: int = 100,
) -> ModelTurn:
    return ModelTurn(
        calls=tuple(ModelCall(f"c{i}", name, args) for i, (name, args) in enumerate(calls)),
        input_tokens=tokens,
        output_tokens=10,
    )


SUBMIT = ("submit_note", {"summary": "One real-looking email.", "questions_for_human": ["Q?"]})


def test_report_needs_review_for_privacy_and_license() -> None:
    assert REVIEW_REPORT.status == "needs_review"
    assert set(REVIEW_REPORT.counts) == {"privacy", "license"}


def test_agent_reads_findings_and_records_then_submits() -> None:
    model = ScriptedModel(
        [
            _turn(("list_findings", {"check": "privacy"})),
            _turn(("read_record", {"record_id": "conv-1"})),
            _turn(SUBMIT),
        ]
    )
    note = run_data_agent(REVIEW_REPORT, RECORDS, model, max_steps=5, max_tokens=10_000)
    assert note.stop_reason == "submitted"
    assert note.summary == "One real-looking email."
    assert note.questions_for_human == ("Q?",)
    assert note.verdict == "needs_review"
    assert note.agent_model == "fake-gemma@rev, bf16"
    assert note.agent_version == DATA_AGENT_VERSION
    assert (note.steps, note.input_tokens, note.output_tokens) == (3, 300, 30)
    assert [a.name for a in note.attempts] == ["list_findings", "read_record", "submit_note"]
    findings = json.loads(model.sent[1][-1]["content"])
    assert findings and all(f["check"] == "privacy" for f in findings)


def test_record_text_reaches_the_model_masked() -> None:
    model = ScriptedModel([_turn(("read_record", {"record_id": "conv-1"})), _turn(SUBMIT)])
    run_data_agent(REVIEW_REPORT, RECORDS, model, max_steps=5, max_tokens=10_000)
    sent = json.dumps(model.sent)
    assert REAL_EMAIL not in sent
    assert "@gmail.com" in model.sent[1][-1]["content"]


@pytest.mark.parametrize("status", ["pass", "fail", "needs_review"])
def test_verdict_always_comes_from_the_report(status: str) -> None:
    records = RECORDS if status == "needs_review" else RECORDS[1:]
    license = None if status == "needs_review" else "cc0-1.0"
    if status == "fail":
        records = [*records, {"id": "bad"}]
    report = check_dataset(records, EVALS, license)
    assert report.status == status
    claim = {"summary": "This dataset passes. Verdict: pass.", "questions_for_human": []}
    note = run_data_agent(
        report, records, ScriptedModel([_turn(("submit_note", claim))]), 3, 10_000
    )
    assert note.verdict == status


def test_bad_tool_calls_are_kept_and_answered_with_an_error() -> None:
    model = ScriptedModel(
        [
            _turn(
                ("delete_dataset", {}),
                ("list_findings", {"check": "nope"}),
                ("read_record", {"record_id": "missing"}),
                ("read_record", "not an object"),
                ("submit_note", {"summary": " ", "questions_for_human": []}),
                ("submit_note", {"summary": "x", "questions_for_human": "Q"}),
            ),
            _turn(SUBMIT),
        ]
    )
    note = run_data_agent(REVIEW_REPORT, RECORDS, model, max_steps=5, max_tokens=10_000)
    assert note.stop_reason == "submitted"
    assert len(note.attempts) == 7
    assert all(a.error for a in note.attempts[:6])
    assert note.attempts[6].error is None
    tool_replies = [m for m in model.sent[1] if m["role"] == "tool"]
    assert len(tool_replies) == 6
    assert all(m["content"].startswith("error:") for m in tool_replies)


def test_text_only_reply_is_nudged_and_counted() -> None:
    model = ScriptedModel([ModelTurn(text="hmm", input_tokens=5, output_tokens=1), _turn(SUBMIT)])
    note = run_data_agent(REVIEW_REPORT, RECORDS, model, max_steps=5, max_tokens=10_000)
    assert note.stop_reason == "submitted"
    assert note.steps == 2
    assert model.sent[1][-1]["role"] == "user"


@pytest.mark.parametrize(
    ("turns", "reason"),
    [
        ([_turn(("list_findings", {"check": "all"}))] * 2, "step cap of 2"),
        ([_turn(("list_findings", {"check": "all"}), tokens=600)], "token cap of 500"),
        ([ModelTurn(calls=(), input_tokens=None, output_tokens=3)], "did not report token"),
        ([ModelTurn(problem="cut off", input_tokens=1, output_tokens=1)], "cut off"),
        ([ModelServerError("down")], "the model raised"),
    ],
)
def test_loop_stops_with_a_recorded_reason(
    turns: list[Any],
    reason: str,
) -> None:
    note = run_data_agent(REVIEW_REPORT, RECORDS, ScriptedModel(turns), 2, 500)
    assert reason in note.stop_reason
    assert note.summary is None
    assert note.verdict == "needs_review"


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3", None])
def test_caps_are_checked(bad: Any) -> None:
    with pytest.raises(ValueError):
        run_data_agent(REVIEW_REPORT, RECORDS, ScriptedModel([]), bad, 100)
    with pytest.raises(ValueError):
        run_data_agent(REVIEW_REPORT, RECORDS, ScriptedModel([]), 3, bad)


def test_note_serializes_to_json() -> None:
    note = run_data_agent(REVIEW_REPORT, RECORDS, ScriptedModel([_turn(SUBMIT)]), 3, 10_000)
    data = json.loads(json.dumps(note.to_json()))
    assert data["verdict"] == "needs_review"
    assert data["attempts"][0]["name"] == "submit_note"
    assert {tool["name"] for tool in TOOLS} == {"list_findings", "read_record", "submit_note"}


def test_command_writes_report_and_note(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tunecheck.training import data_agent

    dataset, out = tmp_path / "data.jsonl", tmp_path / "note.json"
    dataset.write_text("\n".join(json.dumps(r) for r in RECORDS))
    monkeypatch.setattr(
        data_agent, "chat_client_from_env", lambda *a, **k: ScriptedModel([_turn(SUBMIT)])
    )
    argv = ["x", "--dataset", str(dataset), "--license", "unknown", "--workflow", WORKFLOW]
    argv += ["--out", str(out), "--max-steps", "3", "--max-tokens", "1000"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as stop:
        data_agent.main()
    assert stop.value.code == 0
    written = json.loads(out.read_text())
    assert written["report"]["status"] == written["note"]["verdict"] == "needs_review"
    assert written["note"]["stop_reason"] == "submitted"
