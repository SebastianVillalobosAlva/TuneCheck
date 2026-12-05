"""The training agent's model step: the agents' model explains a training job to a person.

run_training_job (job.py) decides, in code, how a job stands: done or failed, the failure
kind, and whether another attempt may run. The retry itself is the orchestrator's choice at
TRAINING_FAILED, also made in code. This module adds the part a model is good at and code is
not: reading the job's state and attempt log, and writing a short note for the person who
owns the run, saying what happened and what they could try. It runs on the agents'
self-hosted model (decision 0009) through the shared client in tunecheck.agent_model
(decision 0011), the same way as the data agent (data_agent.py).

What the model can and cannot do:
- It reads the job's spec, its state (status, failure kind, reason, steps saved, seconds),
  and its attempts, one at a time. These come from job-state.json; no training data does.
- It ends by calling submit_note with a summary and suggested actions for a person.
- It never changes the outcome. TrainingAgentNote.status, failure_kind and may_run_again are
  copied from the job's state and job.py's own rule, and nothing the model writes is read
  back into a retry, a score or a decision (hard rule 2). A suggestion is only text.

The loop has a step cap and a token cap, passed in by the caller. It stops, and says why in
`stop_reason`, when the model submits, a cap is reached, the server reports no token counts,
the reply cannot be used (`ModelTurn.problem`), or the server fails. Every tool call the
model attempted is kept in `attempts`, valid or not.

Run it on a job folder (reads TUNECHECK_TRAINING_* or the shared TUNECHECK_AGENT_* settings):

    uv run python -m tunecheck.training.training_agent --job-dir runs/job-1 \
        --max-attempts 2 --out training-agent-note.json --max-steps 8 --max-tokens 30000
"""

import argparse
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tunecheck.agent_model import ModelServerError, chat_client_from_env
from tunecheck.training.data_agent import (
    AgentModel,
    ToolAttempt,
    _assistant_message,
    _check_caps,
    _submitted,
    _turn_stop,
)
from tunecheck.training.job import JOB_STATE_VERSION, STATE_FILE, _refusal, _State

logger = logging.getLogger(__name__)

# Bump when the prompt, the tools, or the stop rules change, so notes can be told apart.
TRAINING_AGENT_VERSION: int = 2
AGENT: str = "TRAINING"
# The most tokens one reply may write. A submit_note call is a few hundred tokens.
DEFAULT_MAX_OUTPUT_TOKENS: int = 1024

SYSTEM_PROMPT = """You are TuneCheck's training agent. A QLoRA training job has run, and code \
has already decided how it stands: status {status}, failure kind {failure_kind}, and \
{may_run_again}. You cannot change that, start or stop training, or choose a retry. Nothing \
you write is used as a score or a decision.

Your job is to write a short note for the person who owns this run:
1. Say in plain words what happened: how many attempts ran, how far each got, and how it \
ended.
2. If it failed, say what the failure kind and reason suggest, and what a person could try \
before running again (for example a shorter sequence limit after out_of_memory). Say what \
you could not tell from the state.
3. List suggested actions for the person. Do not claim the adapter is good or safe.
Use read_job and read_attempt, then call submit_note once."""

TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "read_job",
        "description": (
            "Read the job: its spec (base model and revision, dataset digest, recipe, seed, "
            "total steps) and its state (status, failure_kind, reason, attempts, steps_done, "
            "training_s). Call it first."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "read_attempt",
        "description": (
            "Read one attempt from the job's attempt log, by number from 1: the step it "
            "started from, the step it saved up to, its seconds, and its outcome "
            "('done' or a failure kind). The reason text is kept only for the last attempt, "
            "in read_job."
        ),
        "parameters": {
            "type": "object",
            "properties": {"attempt": {"type": "integer"}},
            "required": ["attempt"],
        },
    },
    {
        "name": "submit_note",
        "description": (
            "Finish: submit the note for the person who owns the run. Call it once. summary "
            "is a few plain sentences; questions_for_human lists suggested actions or "
            "questions for the person (may be empty if nothing needs a person)."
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


def _may_run_again(
    state: Mapping[str, Any],
    max_attempts: int,
) -> bool:
    """job.py's own rule: another attempt runs only if the job is not done and not refused.

    Calls job.py's _refusal on the saved state, so a missing checkpoint, a failure kind
    that fails again, and used-up attempts all count, exactly as run_training_job decides.
    """
    if state.get("status") == "done":
        return False
    try:
        saved = _State(**state)
    except TypeError:
        return False
    return _refusal(saved, max_attempts) is None


def load_job_state(
    job_dir: Path,
) -> dict[str, Any]:
    """Read a job folder's job-state.json.

    Raises:
        ValueError: If the file is missing, unreadable, or from another state version.
    """
    path = job_dir / STATE_FILE
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} cannot be read: {error}") from error
    if not isinstance(state, dict) or state.get("state_version") != JOB_STATE_VERSION:
        raise ValueError(f"{path} is not a job state of version {JOB_STATE_VERSION}")
    return state


@dataclass(frozen=True)
class TrainingAgentNote:
    """What the training agent produced for one job.

    Attributes:
        job_id: The job's id, from its spec.
        status: The job's status, copied from its state. The model cannot change it.
        failure_kind: The job's failure kind, copied from its state.
        may_run_again: Whether job.py would start another attempt, from code.
        attempts_used: Attempts started, from the state.
        agent_model: "<model>@<revision>, <quantization>", from the client.
        stop_reason: "submitted", or why the loop stopped without a note.
        steps: Model turns used.
        input_tokens: Prompt tokens the server reported, summed over turns.
        output_tokens: Reply tokens the server reported, summed over turns.
        summary: The model's summary, or None if it never submitted.
        questions_for_human: The model's suggested actions and questions.
        attempts: Every tool call the model attempted, in order.
        agent_version: TRAINING_AGENT_VERSION when the note was made.
    """

    job_id: str
    status: str
    failure_kind: str | None
    may_run_again: bool
    attempts_used: int
    agent_model: str
    stop_reason: str
    steps: int
    input_tokens: int
    output_tokens: int
    summary: str | None = None
    questions_for_human: tuple[str, ...] = ()
    attempts: tuple[ToolAttempt, ...] = field(default_factory=tuple)
    agent_version: int = TRAINING_AGENT_VERSION

    def to_json(self) -> dict[str, Any]:
        """The note as plain JSON types."""
        data = {key: value for key, value in vars(self).items() if key != "attempts"}
        data["questions_for_human"] = list(self.questions_for_human)
        data["attempts"] = [vars(attempt) for attempt in self.attempts]
        return data


def _run_tool(
    name: Any,
    arguments: Any,
    state: Mapping[str, Any],
) -> tuple[str | None, str]:
    """Run read_job or read_attempt. Returns (error, text for the model)."""
    args = arguments if isinstance(arguments, Mapping) else {}
    if name == "read_job":
        keys = ("status", "failure_kind", "reason", "attempts", "steps_done", "training_s")
        return None, json.dumps({"spec": state.get("spec"), **{k: state.get(k) for k in keys}})
    if name == "read_attempt":
        log = state.get("attempt_log") or []
        number = args.get("attempt")
        if type(number) is not int or not 1 <= number <= len(log):
            return f"attempt must be a whole number from 1 to {len(log)}", ""
        return None, json.dumps(log[number - 1])
    return f"unknown tool {name!r}; use read_job, read_attempt or submit_note", ""


def _note(
    state: Mapping[str, Any],
    max_attempts: int,
    model: AgentModel,
    stop_reason: str,
    used: dict[str, int],
    attempts: list[ToolAttempt],
    submitted: tuple[str, tuple[str, ...]] | None = None,
) -> TrainingAgentNote:
    """The note for this run. The outcome always comes from the state and job.py's rule."""
    return TrainingAgentNote(
        job_id=str((state.get("spec") or {}).get("job_id")),
        status=str(state.get("status")),
        failure_kind=state.get("failure_kind"),
        may_run_again=_may_run_again(state, max_attempts),
        attempts_used=int(state.get("attempts", 0)),
        agent_model=model.name,
        stop_reason=stop_reason,
        steps=used["steps"],
        input_tokens=used["input"],
        output_tokens=used["output"],
        summary=submitted[0] if submitted else None,
        questions_for_human=submitted[1] if submitted else (),
        attempts=tuple(attempts),
    )


def _first_messages(
    state: Mapping[str, Any],
    max_attempts: int,
) -> list[dict[str, Any]]:
    """The system prompt, with the code's outcome, and the opening request."""
    again = _may_run_again(state, max_attempts)
    may = "another attempt may run" if again else "no further attempt will run"
    prompt = SYSTEM_PROMPT.format(
        status=state.get("status"), failure_kind=state.get("failure_kind"), may_run_again=may
    )
    opening = (
        f"Job {(state.get('spec') or {}).get('job_id')}: {state.get('attempts', 0)} of "
        f"{max_attempts} attempts used. Write the note."
    )
    return [{"role": "system", "content": prompt}, {"role": "user", "content": opening}]


def run_training_agent(
    state: Mapping[str, Any],
    max_attempts: int,
    model: AgentModel,
    max_steps: int,
    max_tokens: int,
) -> TrainingAgentNote:
    """Have the agents' model write a note on how a training job went.

    Args:
        state: The job's job-state.json, as load_job_state reads it.
        max_attempts: The attempt ceiling the job ran under, for job.py's rule.
        model: The agents' model (OpenAIChatClient from chat_client_from_env("TRAINING")).
        max_steps: The most model turns the loop may use.
        max_tokens: The most prompt plus reply tokens the loop may use in total.

    Returns:
        The note. A run that stops without submit_note still returns a note, with
        summary None and the reason in stop_reason.

    Raises:
        ValueError: If max_steps, max_tokens or max_attempts is not a whole number of at
            least 1.
    """
    _check_caps(max_steps, max_tokens)
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError(f"max_attempts must be a whole number of at least 1, got {max_attempts!r}")
    messages = _first_messages(state, max_attempts)
    used, attempts = {"steps": 0, "input": 0, "output": 0}, []
    for step in range(1, max_steps + 1):
        try:
            turn = model.chat(messages, TOOLS)
        except ModelServerError as error:
            stop = f"the model raised {error!r}"
            return _note(state, max_attempts, model, stop, used, attempts)
        used["steps"] = step
        stop = _turn_stop(turn, used, max_tokens)
        if stop:
            return _note(state, max_attempts, model, stop, used, attempts)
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
                    return _note(state, max_attempts, model, "submitted", used, attempts, result)
            else:
                error, text = _run_tool(call.name, call.arguments, state)
                attempts.append(ToolAttempt(step, call.name, call.arguments, error))
            content = f"error: {error}" if error else text
            messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
    stop = f"reached the step cap of {max_steps} without submit_note"
    return _note(state, max_attempts, model, stop, used, attempts)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Have the training agent explain a training job's state to a person."
    )
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--max-attempts", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    """Read the job's state, run the training agent, and write the note to --out."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args()
    state = load_job_state(args.job_dir)
    client = chat_client_from_env(AGENT, default_max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS)
    note = run_training_agent(state, args.max_attempts, client, args.max_steps, args.max_tokens)
    args.out.write_text(json.dumps({"job_state": state, "note": note.to_json()}, indent=2))
    logger.info(f"job {note.status} (from code); agent stop: {note.stop_reason}; wrote {args.out}")
    raise SystemExit(0 if note.stop_reason == "submitted" else 3)


if __name__ == "__main__":
    main()
