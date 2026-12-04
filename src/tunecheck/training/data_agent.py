"""The data agent's model step: the agents' model explains a data check report to a person.

check_dataset (data_check.py) decides, in code, whether a training dataset passes, fails, or
needs a human. This module adds the part a model is good at and code is not: reading the
findings, looking at the flagged records, and writing a short note for the person who must
approve or reject the dataset. It runs on the agents' self-hosted model (decision 0009)
through the shared client in tunecheck.agent_model (decision 0011).

What the model can and cannot do:
- It reads the report summary, lists findings by check, and reads flagged records. Record
  text reaches it with every email local part, phone number, SSN-shaped and card-shaped
  number masked, the same masking the report uses. Names and addresses are not masked.
- It ends by calling submit_note with a summary and the questions a person must answer.
- It never changes the verdict. DataAgentNote.verdict is copied from the report, and nothing
  the model writes is read back into any check, score or decision (hard rule 2). The note
  does not certify a license or legal compliance.

The loop has a step cap and a token cap, passed in by the caller. It stops, and says why in
`stop_reason`, when the model submits, a cap is reached, the server reports no token counts,
the reply cannot be used (`ModelTurn.problem`), or the server fails. Every tool call the
model attempted is kept in `attempts`, valid or not.

Run it on a dataset (reads TUNECHECK_DATA_* or the shared TUNECHECK_AGENT_* settings):

    uv run python -m tunecheck.training.data_agent --dataset data.jsonl --license unknown \
        --workflow customer_support_v2 --out data-agent-note.json --max-steps 8 \
        --max-tokens 40000
"""

import argparse
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tunecheck.agent_model import ModelServerError, ModelTurn, chat_client_from_env
from tunecheck.sandbox import workflow_suites
from tunecheck.training.data_check import (
    _CARD,
    _EMAIL,
    _PHONE,
    _SSN,
    DataReport,
    _mask,
    _record_text,
    check_dataset,
    fingerprint_evals,
    load_jsonl,
)

logger = logging.getLogger(__name__)

# Bump when the prompt, the tools, or the stop rules change, so notes can be told apart.
DATA_AGENT_VERSION: int = 1
AGENT: str = "DATA"
# The most tokens one reply may write. A submit_note call is a few hundred tokens.
DEFAULT_MAX_OUTPUT_TOKENS: int = 1024
RECORD_CHARS: int = 2000
CHECKS: tuple[str, ...] = (
    "format",
    "duplicate",
    "eval_overlap",
    "template_leak",
    "license",
    "privacy",
)

SYSTEM_PROMPT = """You are TuneCheck's data agent. A code check has already read a training \
dataset and decided its verdict: {verdict}. You cannot change the verdict, and nothing you \
write is used as a score.

Your job is to write a short note for the person who will approve or reject this dataset:
1. Say in plain words what the check found, by kind of finding.
2. For license and privacy findings, read the flagged records and say which look like real \
problems and which look like test or example data. Say what you could not tell.
3. List the questions the person must answer before training, such as who holds the \
license or whether a flagged email belongs to a real person.
Do not claim the dataset is legally compliant. Use list_findings and read_record, then call \
submit_note once."""

TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "list_findings",
        "description": (
            "List the data check's findings of one kind, or of every kind with 'all'. Each "
            "finding has check, severity ('fail' or 'review'), record_id (null for the whole "
            "dataset), and detail. Personal data in details is already masked."
        ),
        "parameters": {
            "type": "object",
            "properties": {"check": {"type": "string", "enum": [*CHECKS, "all"]}},
            "required": ["check"],
        },
    },
    {
        "name": "read_record",
        "description": (
            f"Read one training record's conversation text by its id, up to {RECORD_CHARS} "
            "characters, system prompt left out. Emails, phone numbers, SSN-shaped and "
            "card-shaped numbers are masked. Use it to judge a flagged record."
        ),
        "parameters": {
            "type": "object",
            "properties": {"record_id": {"type": "string"}},
            "required": ["record_id"],
        },
    },
    {
        "name": "submit_note",
        "description": (
            "Finish: submit the note for the person reviewing the dataset. Call it once. "
            "summary is a few plain sentences; questions_for_human lists what a person must "
            "decide before training (may be empty if nothing needs a person)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "questions_for_human": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["summary", "questions_for_human"],
        },
    },
)


class AgentModel(Protocol):
    """The model the loop talks to: the shared OpenAIChatClient, or a fake in tests."""

    name: str

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> ModelTurn: ...


def _masked(
    text: str,
) -> str:
    """The text with personal-data-shaped strings masked, as the report masks them."""

    def email(match: re.Match[str]) -> str:
        local, domain = match.group(0).split("@", 1)
        return f"{_mask(local)}@{domain}"

    text = _EMAIL.sub(email, text)
    for pattern in (_SSN, _PHONE, _CARD):
        text = pattern.sub(lambda match: _mask(match.group(0)), text)
    return text


def _summary(
    report: DataReport,
) -> dict[str, Any]:
    """What the model sees first: the report without its findings."""
    return {
        "verdict": report.status,
        "n_records": report.n_records,
        "license": report.license,
        "finding_counts": dict(report.counts),
        "findings_shown": len(report.findings),
        "checked_against": list(report.checked_against),
        "check_version": report.check_version,
    }


@dataclass(frozen=True)
class ToolAttempt:
    """One tool call the model attempted, kept whether it worked or not.

    Attributes:
        step: The model turn it came from, counted from 1.
        name: The tool name as the model sent it.
        arguments: The arguments as the model sent them.
        error: Why the call was refused, or None if it ran.
    """

    step: int
    name: Any
    arguments: Any
    error: str | None = None


@dataclass(frozen=True)
class DataAgentNote:
    """What the data agent produced for one report.

    Attributes:
        verdict: The report's status, copied from code. The model cannot change it.
        content_digest: The checked dataset's digest, from the report.
        check_version: DATA_CHECK_VERSION of the report.
        agent_version: DATA_AGENT_VERSION when the note was made.
        agent_model: "<model>@<revision>, <quantization>", from the client.
        summary: The model's summary, or None if it never submitted.
        questions_for_human: The model's questions for the reviewer.
        stop_reason: "submitted", or why the loop stopped without a note.
        steps: Model turns used.
        input_tokens: Prompt tokens the server reported, summed over turns.
        output_tokens: Reply tokens the server reported, summed over turns.
        attempts: Every tool call the model attempted, in order.
    """

    verdict: str
    content_digest: str | None
    check_version: int
    agent_model: str
    stop_reason: str
    steps: int
    input_tokens: int
    output_tokens: int
    summary: str | None = None
    questions_for_human: tuple[str, ...] = ()
    attempts: tuple[ToolAttempt, ...] = field(default_factory=tuple)
    agent_version: int = DATA_AGENT_VERSION

    def to_json(self) -> dict[str, Any]:
        """The note as plain JSON types."""
        data = {key: value for key, value in vars(self).items() if key != "attempts"}
        data["questions_for_human"] = list(self.questions_for_human)
        data["attempts"] = [vars(attempt) for attempt in self.attempts]
        return data


def _submitted(
    arguments: Any,
) -> tuple[str, tuple[str, ...]] | str:
    """The note's summary and questions, or why the submit_note arguments are refused."""
    if not isinstance(arguments, Mapping):
        return "arguments must be a JSON object"
    summary, questions = arguments.get("summary"), arguments.get("questions_for_human")
    if not isinstance(summary, str) or not summary.strip():
        return "summary must be a non-empty string"
    if not isinstance(questions, list) or not all(isinstance(q, str) for q in questions):
        return "questions_for_human must be a list of strings"
    return summary.strip(), tuple(q.strip() for q in questions if q.strip())


def _run_tool(
    name: Any,
    arguments: Any,
    report: DataReport,
    records: Mapping[str, Mapping[str, Any]],
) -> tuple[str | None, str]:
    """Run list_findings or read_record. Returns (error, text for the model)."""
    args = arguments if isinstance(arguments, Mapping) else {}
    if name == "list_findings":
        check = args.get("check")
        if check != "all" and check not in CHECKS:
            return f"check must be one of {[*CHECKS, 'all']}", ""
        found = [vars(f) for f in report.findings if check in ("all", f.check)]
        return None, json.dumps(found)
    if name == "read_record":
        record = (
            records.get(args.get("record_id")) if isinstance(args.get("record_id"), str) else None
        )
        if record is None:
            return f"no record with id {args.get('record_id')!r}", ""
        return None, _masked(_record_text(record))[:RECORD_CHARS]
    return f"unknown tool {name!r}; use list_findings, read_record or submit_note", ""


def _check_caps(
    max_steps: Any,
    max_tokens: Any,
) -> None:
    """Refuse caps the loop cannot run with."""
    for label, value in (("max_steps", max_steps), ("max_tokens", max_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{label} must be a whole number of at least 1, got {value!r}")


def _assistant_message(
    turn: ModelTurn,
    step: int,
) -> tuple[dict[str, Any], list[str]]:
    """The turn as a history message, with a call id for every call."""
    ids = [
        call.call_id if isinstance(call.call_id, str) and call.call_id else f"call-{step}-{i}"
        for i, call in enumerate(turn.calls)
    ]
    calls = [
        {"id": call_id, "name": str(call.name), "arguments": call.arguments}
        for call_id, call in zip(ids, turn.calls, strict=True)
    ]
    return {"role": "assistant", "content": turn.text, "tool_calls": calls}, ids


def _note(
    report: DataReport,
    model: AgentModel,
    stop_reason: str,
    used: dict[str, int],
    attempts: list[ToolAttempt],
    submitted: tuple[str, tuple[str, ...]] | None = None,
) -> DataAgentNote:
    """The note for this run. The verdict always comes from the report."""
    return DataAgentNote(
        verdict=report.status,
        content_digest=report.content_digest,
        check_version=report.check_version,
        agent_model=model.name,
        stop_reason=stop_reason,
        steps=used["steps"],
        input_tokens=used["input"],
        output_tokens=used["output"],
        summary=submitted[0] if submitted else None,
        questions_for_human=submitted[1] if submitted else (),
        attempts=tuple(attempts),
    )


def _turn_stop(
    turn: ModelTurn,
    used: dict[str, int],
    max_tokens: int,
) -> str | None:
    """Add the turn's tokens to the count, and say why the loop must stop, if it must."""
    if turn.input_tokens is None or turn.output_tokens is None:
        return "the server did not report token counts, so the token cap cannot be kept"
    used["input"] += turn.input_tokens
    used["output"] += turn.output_tokens
    if turn.problem:
        return turn.problem
    if used["input"] + used["output"] > max_tokens:
        return f"reached the token cap of {max_tokens} without submit_note"
    return None


def run_data_agent(
    report: DataReport,
    records: Sequence[Any],
    model: AgentModel,
    max_steps: int,
    max_tokens: int,
) -> DataAgentNote:
    """Have the agents' model write a reviewer's note on a data check report.

    Args:
        report: The report from check_dataset. Its status is the verdict, unchanged.
        records: The dataset the report checked; read_record looks records up by id.
        model: The agents' model (OpenAIChatClient from chat_client_from_env("DATA")).
        max_steps: The most model turns the loop may use.
        max_tokens: The most prompt plus reply tokens the loop may use in total.

    Returns:
        The note. A run that stops without submit_note still returns a note, with
        summary None and the reason in stop_reason.

    Raises:
        ValueError: If max_steps or max_tokens is not a whole number of at least 1.
    """
    _check_caps(max_steps, max_tokens)
    by_id = {r["id"]: r for r in records if isinstance(r, Mapping) and isinstance(r.get("id"), str)}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(verdict=report.status)},
        {"role": "user", "content": json.dumps(_summary(report))},
    ]
    used, attempts = {"steps": 0, "input": 0, "output": 0}, []
    for step in range(1, max_steps + 1):
        try:
            turn = model.chat(messages, TOOLS)
        except ModelServerError as error:
            return _note(report, model, f"the model raised {error!r}", used, attempts)
        used["steps"] = step
        stop = _turn_stop(turn, used, max_tokens)
        if stop:
            return _note(report, model, stop, used, attempts)
        if not turn.calls:
            messages.append({"role": "assistant", "content": turn.text})
            messages.append({"role": "user", "content": "Use a tool. Finish with submit_note."})
            continue
        message, ids = _assistant_message(turn, step)
        messages.append(message)
        for call_id, call in zip(ids, turn.calls, strict=True):
            if call.name == "submit_note":
                result = _submitted(call.arguments)
                error, text = (result, "") if isinstance(result, str) else (None, "")
                attempts.append(ToolAttempt(step, call.name, call.arguments, error))
                if error is None:
                    return _note(report, model, "submitted", used, attempts, result)
            else:
                error, text = _run_tool(call.name, call.arguments, report, by_id)
                attempts.append(ToolAttempt(step, call.name, call.arguments, error))
            content = f"error: {error}" if error else text
            messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
    return _note(
        report, model, f"reached the step cap of {max_steps} without submit_note", used, attempts
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check a dataset, then have the data agent explain the report."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--license", required=True, help="license id, or 'unknown'")
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    """Run the data check, then the data agent, and write both to --out."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args()
    records = load_jsonl(args.dataset)
    license = None if args.license.strip().casefold() == "unknown" else args.license
    report = check_dataset(records, fingerprint_evals(workflow_suites(args.workflow)), license)
    client = chat_client_from_env(AGENT, default_max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS)
    note = run_data_agent(report, records, client, args.max_steps, args.max_tokens)
    args.out.write_text(json.dumps({"report": report.to_json(), "note": note.to_json()}, indent=2))
    logger.info(
        f"verdict {note.verdict} (from code); agent stop: {note.stop_reason}; wrote {args.out}"
    )
    raise SystemExit(0 if note.stop_reason == "submitted" else 3)


if __name__ == "__main__":
    main()
