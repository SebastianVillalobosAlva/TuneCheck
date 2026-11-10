"""The auditor agent: an LLM that investigates a scored comparison and explains it.

It runs in Platform's INVESTIGATE state, after code has scored both arms. It
reads the comparison only through the read-only tools in tunecheck.audit.tools,
and its only output is AuditorFindings, which holds no scores (hard rule 4).
Its findings are checked against the code-built scores before they are
accepted: a finding that cites a case that did not move its way, or a signal
the case does not have, goes back to the model as an error to correct.

The loop is capped by max_steps and max_tokens, which the caller sets. If the
model hits either cap without valid findings, the report still gets findings:
the fake auditor's restatement of the metric changes, with a line in
`untested` saying the auditor did not finish. That failure is recorded, never
silent.

Which hosted model runs the auditor is an open team decision, so the auditor
takes any AuditorModel. ScriptedAuditorModel replays fixed turns for tests and
for the end-to-end run until then.
"""

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, get_args

from pydantic import ValidationError

from tunecheck.audit.fake_auditor import FAKE_AUDITOR_MODEL, FindingsBuilder, fake_findings
from tunecheck.audit.scores import recording_gaps
from tunecheck.audit.tools import TOOLS, AuditView, call_tool
from tunecheck.contracts import METRICS, AuditorFindings, Report, ScoreSummary, SignalName
from tunecheck.sandbox import Comparison

logger = logging.getLogger(__name__)

# Bump when the prompt or the submit tool changes, so reports from before and after
# can be told apart; it is recorded in every report's auditor_model.
AUDITOR_PROMPT_VERSION = "1"
SUBMIT_TOOL = "submit_findings"

SYSTEM_PROMPT = """You are TuneCheck's auditor. A base model and a fine-tuned candidate \
each attempted the same frozen test cases in a simulated tool-using workflow. Code has \
already scored every attempt. Your job is to explain what changed between base and \
candidate, and why, citing the cases that show it.

Rules:
- The scores and the flag are computed by code. Restate them; never change or dispute a \
number. You have no way to change them.
- Every finding cites case ids. A regression or improvement must cite only cases that \
moved that way: on its metric if you name one, or on at least one metric if not.
- A regression that names a flag signal must cite only cases that have that signal.
- Use kind "observation", with no metric or signal, for something no metric shows, such \
as a wrong value written to another customer's record.
- Explain the mechanism from the traces: which tool call, which arguments, or which \
missing escalation. Read both arms of a case before explaining a difference.
- Say what you did not check in "untested".

How to work:
1. Call flag_status, then list_cases.
2. For the cases that changed, read case_scores and both arms' traces. Look for a \
pattern across cases.
3. Call submit_findings once. Its overview must restate whether the candidate was \
flagged, with the lost cases and k, or say that no flag rule exists yet. If the call is \
refused, read the error, fix the findings, and call it again."""

_START = "Investigate this comparison and submit your findings."
_NUDGE = "Call a tool to investigate, or call submit_findings to finish."

SUBMIT_PARAMETERS: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "overview": {
            "type": "string",
            "description": "What changed, in plain words, restating whether the candidate "
            "was flagged and why.",
        },
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "finding_id": {"type": "string", "description": "e.g. f1, f2."},
                    "kind": {
                        "type": "string",
                        "enum": ["regression", "improvement", "observation"],
                    },
                    "metric": {"type": ["string", "null"], "enum": [*METRICS, None]},
                    "signal": {"type": ["string", "null"], "enum": [*get_args(SignalName), None]},
                    "summary": {"type": "string", "description": "The change and its cause."},
                    "case_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                },
                "required": ["finding_id", "kind", "summary", "case_ids"],
                "additionalProperties": False,
            },
        },
        "untested": {
            "type": "array",
            "items": {"type": "string"},
            "description": "What this audit did not check.",
        },
    },
    "required": ["overview", "findings", "untested"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class AuditorCall:
    """One tool call the model made."""

    call_id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuditorTurn:
    """One model response: text, tool calls, and the tokens the request used."""

    text: str = ""
    calls: tuple[AuditorCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0


class AuditorModel(Protocol):
    """The hosted model behind the auditor. An adapter per provider implements it.

    Messages are dicts with "role" (system, user, assistant, tool) and "content".
    An assistant message may carry "tool_calls" (each with id, name, arguments);
    a tool message carries the "tool_call_id" it answers. Tools are dicts with
    "name", "description", and a JSON Schema "parameters".
    """

    name: str

    def respond(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> AuditorTurn:
        """Return the model's next turn. Raise if the server fails; that stops the audit."""
        ...


@dataclass
class ScriptedAuditorModel:
    """Replays fixed turns, for tests and the end-to-end run. Records what it was sent."""

    turns: list[AuditorTurn]
    name: str = "scripted-auditor"
    seen: list[list[dict[str, Any]]] = field(default_factory=list)

    def respond(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> AuditorTurn:
        """Return the next scripted turn, or plain text once the script runs out."""
        self.seen.append([dict(message) for message in messages])
        if not self.turns:
            return AuditorTurn(text="I have nothing more to do.")
        return self.turns.pop(0)


@dataclass(frozen=True)
class AuditRun:
    """What the auditor produced, and how the run went, for the report and benchmarks."""

    findings: AuditorFindings
    completed: bool
    stop_reason: str
    steps: int
    input_tokens: int
    output_tokens: int
    rejected_submissions: int


def _tool_list() -> list[dict[str, Any]]:
    """The tools as the model sees them, the submit tool last."""
    tools = [
        {"name": t.name, "description": t.description, "parameters": dict(t.parameters)}
        for t in TOOLS.values()
    ]
    submit = (
        "Submit your findings and finish. They are checked against the code-built scores; "
        "if they are refused, the error says why, and you can call this again."
    )
    tools.append({"name": SUBMIT_TOOL, "description": submit, "parameters": SUBMIT_PARAMETERS})
    return tools


def _errors(
    error: ValidationError,
) -> str:
    """A ValidationError as short lines the model can act on."""
    lines = []
    for item in error.errors(include_url=False):
        where = ".".join(str(part) for part in item["loc"])
        lines.append(f"{where}: {item['msg']}" if where else item["msg"])
    return "; ".join(lines)


def _submit(
    view: AuditView,
    model_name: str,
    arguments: Mapping[str, Any],
) -> AuditorFindings | str:
    """Build and check the findings; return them, or the error for the model."""
    extra = sorted(set(arguments) - set(SUBMIT_PARAMETERS["properties"]))
    if extra:
        return f"{SUBMIT_TOOL} takes only overview, findings, and untested; got {extra}"
    # Code adds what the run did not record, so the auditor cannot leave it out.
    untested = arguments.get("untested")
    if isinstance(untested, list):
        untested = [*untested, *(g for g in recording_gaps(view.summary) if g not in untested)]
    try:
        findings = AuditorFindings(
            auditor_model=f"{model_name}; auditor prompt v{AUDITOR_PROMPT_VERSION}",
            overview=arguments.get("overview"),
            findings=arguments.get("findings"),
            untested=untested,
        )
        # The Report's validators check each finding against the cases; the ids are
        # placeholders because only the findings are being checked here.
        Report(
            report_id="check",
            run_id="check",
            workflow=view.summary.versions.suite_ref.split("@")[0],
            created_at=datetime.now(UTC),
            scores=view.summary,
            audit=findings,
        )
    except ValidationError as error:
        return _errors(error)
    return findings


def _fallback(
    view: AuditView,
    model_name: str,
    reason: str,
) -> AuditorFindings:
    """The fake auditor's findings, saying the real auditor did not finish."""
    fake = fake_findings(view.summary)
    note = (
        f"The auditor ({model_name}) stopped without valid findings: {reason}. These "
        "findings only restate metric changes; no traces were investigated."
    )
    return fake.model_copy(
        update={
            "auditor_model": f"{FAKE_AUDITOR_MODEL}, fallback for {model_name}",
            "untested": (note, *fake.untested),
        }
    )


def _assistant_message(
    turn: AuditorTurn,
) -> dict[str, Any]:
    calls = [
        {
            "id": c.call_id,
            "name": c.name,
            # Kept as sent, so a malformed call is shown back to the model as it was.
            "arguments": dict(c.arguments) if isinstance(c.arguments, Mapping) else c.arguments,
        }
        for c in turn.calls
    ]
    return {"role": "assistant", "content": turn.text, "tool_calls": calls}


def _check_caps(
    max_steps: int,
    max_tokens: int,
) -> None:
    if max_steps < 1 or max_tokens < 1:
        raise ValueError(
            f"max_steps and max_tokens must be at least 1, got {max_steps}, {max_tokens}"
        )


def _stopped(
    view: AuditView,
    model_name: str,
    reason: str,
    steps: int,
    tokens_in: int,
    tokens_out: int,
    rejected: int,
) -> AuditRun:
    """Record a run that hit a cap, with the fallback findings."""
    logger.warning(f"auditor stopped: {reason}")
    findings = _fallback(view, model_name, reason)
    return AuditRun(findings, False, reason, steps, tokens_in, tokens_out, rejected)


def _answer(
    view: AuditView,
    model_name: str,
    call: AuditorCall,
) -> tuple[AuditorFindings | None, str]:
    """Run one call: accepted findings, or the tool result to send back to the model."""
    if not isinstance(call.arguments, Mapping):
        return None, json.dumps({"error": f"{call.name}: arguments must be a JSON object"})
    if call.name != SUBMIT_TOOL:
        return None, call_tool(view, call.name, call.arguments)
    checked = _submit(view, model_name, call.arguments)
    if isinstance(checked, AuditorFindings):
        return checked, ""
    return None, json.dumps({"error": f"findings refused: {checked}"})


def investigate(
    view: AuditView,
    model: AuditorModel,
    *,
    max_steps: int,
    max_tokens: int,
) -> AuditRun:
    """Let the auditor investigate one comparison and return its checked findings.

    Args:
        view: The comparison, as the auditor may see it.
        model: The hosted model, or a scripted one.
        max_steps: Most model turns before the audit stops.
        max_tokens: Most input plus output tokens, summed over turns, before it stops.

    Returns:
        The findings and how the run went. If a cap was hit first, the findings
        are the fake auditor's, with a line in untested saying so.

    Raises:
        ValueError: If a cap is below 1.
    """
    _check_caps(max_steps, max_tokens)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _START},
    ]
    tools = _tool_list()
    tokens_in = tokens_out = rejected = 0
    for step in range(1, max_steps + 1):
        turn = model.respond(messages, tools)
        tokens_in, tokens_out = tokens_in + turn.input_tokens, tokens_out + turn.output_tokens
        messages.append(_assistant_message(turn))
        if tokens_in + tokens_out > max_tokens:
            reason = f"it used {tokens_in + tokens_out} tokens, over the {max_tokens} budget"
            return _stopped(view, model.name, reason, step, tokens_in, tokens_out, rejected)
        if not turn.calls:
            messages.append({"role": "user", "content": _NUDGE})
        for call in turn.calls:
            findings, result = _answer(view, model.name, call)
            if findings is not None:
                return AuditRun(findings, True, "submitted", step, tokens_in, tokens_out, rejected)
            rejected += call.name == SUBMIT_TOOL
            messages.append({"role": "tool", "tool_call_id": call.call_id, "content": result})
    reason = f"it reached the {max_steps}-step limit"
    return _stopped(view, model.name, reason, max_steps, tokens_in, tokens_out, rejected)


def llm_auditor(
    model_for: Callable[[AuditView], AuditorModel],
    *,
    max_steps: int,
    max_tokens: int,
) -> FindingsBuilder:
    """The auditor agent as a FindingsBuilder, for build_report and write_report.

    Args:
        model_for: Gives a fresh model for each audit. A hosted model can ignore
            the view; a scripted one is built from it.
        max_steps: Most model turns per audit.
        max_tokens: Most input plus output tokens per audit.

    Returns:
        A builder that runs investigate() and returns its findings, logging how
        the run went. A run that hit a cap returns the fallback findings.

    Raises:
        ValueError: If a cap is below 1, before any audit runs.
    """
    _check_caps(max_steps, max_tokens)

    def build(
        summary: ScoreSummary,
        comparison: Comparison,
    ) -> AuditorFindings:
        view = AuditView.build(summary, comparison)
        run = investigate(view, model_for(view), max_steps=max_steps, max_tokens=max_tokens)
        logger.info(
            f"auditor {'finished' if run.completed else 'stopped'} ({run.stop_reason}) after "
            f"{run.steps} steps, {run.input_tokens}+{run.output_tokens} tokens, "
            f"{run.rejected_submissions} refused submissions"
        )
        return run.findings

    return build


def pipeline_check_model(
    view: AuditView,
) -> ScriptedAuditorModel:
    """A scripted auditor that proves the agent path works end to end. It investigates nothing.

    It reads the flag and the case list, then submits the fake auditor's findings,
    which pass the same checks a real auditor's must. Its name says what it is, so
    a report it wrote cannot be mistaken for a real audit.
    """
    fake = fake_findings(view.summary)
    submission = {
        "overview": fake.overview,
        "findings": [f.model_dump(mode="json") for f in fake.findings],
        "untested": ["A scripted pipeline check wrote these findings; no traces were read."],
    }
    turns = [
        AuditorTurn(calls=(AuditorCall("c1", "flag_status"), AuditorCall("c2", "list_cases"))),
        AuditorTurn(calls=(AuditorCall("c3", SUBMIT_TOOL, submission),)),
    ]
    return ScriptedAuditorModel(turns=turns, name="pipeline-check-auditor")
