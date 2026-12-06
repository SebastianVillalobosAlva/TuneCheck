"""The run database: one row per run, one row per transition.

SQLite from the standard library, stored in one file. Every transition is saved
with its timestamp and reason before the run moves on (hard rule 1). The
database checks each transition against the state machine itself, so an illegal
move cannot be saved even by code that skips the graph.

A run can be in two states at once, one per branch. A move must leave a state
the run is in now, not one it left earlier, so no state can be skipped or
replayed. Each check and its save happen in one SQLite transaction, so two
writers (threads, or the CLI and the web service) cannot both end a run.

Each run keeps the state machine version it started under. Saving a move for a
run from another version is refused, because the moves legal for it may differ.
Failing it is not: FAILED is legal from every state in every version, so a run
left unfinished by an older version can still be ended.

Each move saves what its handler produced (outputs). They are checked here, so
every writer gets the same checks: a dict that reads back the same from JSON,
and a run config only where the state machine expects one. REQUEST sets the
config. TRAINING_FAILED may change only its base_model, only to a smaller
supported model, only for a candidate trained in this run, and only on the
way to PREFLIGHT, which must check the new model (hard rule 1).
The file's tables are versioned too: PRAGMA user_version counts the migrations
applied, and opening a database applies the rest.

At the states where a person decides (WAITING_STATES), the person's choice is
saved in the decisions table with who decided and when. One decision per visit
to the state: the visit is identified by the move that entered it.

Every handler run is saved with its elapsed time and spend, even if its move is
then refused or the run already ended: that time and money were still spent.
Measured time comes from these rows, not from transition timestamps, because
the two branches advance in lock-step (see graph.py).

Every call to an agent's model is saved in agent_calls with the model, the
instance, its seconds and tokens, failed calls included (agent_calls.py).
"""

import json
import logging
import math
import sqlite3
import uuid
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from tunecheck.contracts import RunConfig
from tunecheck.platform.states import (
    BILLED_AS_TRAINING,
    BRANCHES_JOINED,
    BRANCHES_STARTED,
    STATE_MACHINE_VERSION,
    TERMINAL_STATES,
    WAITING_STATES,
    State,
    check_transition,
)

logger = logging.getLogger(__name__)

# The outputs key a state uses to set or change the run's config.
CONFIG_KEY: str = "run_config"

# REQUEST sets the config once. TRAINING_FAILED may switch to a smaller model;
# nothing else may write it (hard rule 5: one config for both arms).
_SETS_CONFIG: State = State.REQUEST
_SWITCHES_MODEL: State = State.TRAINING_FAILED

# The supported base models, smallest first. Written out here rather than read
# from the order of RunConfig's Literal, which promises no order; a test checks
# this lists exactly the contract's models, so adding one fails loudly.
MODELS_BY_SIZE: tuple[str, ...] = ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B")

# The Hub commit each supported model is pinned to (hard rule 8). A switch to a
# smaller model takes its base_revision from here: the run's own base_revision
# names the larger model's weights, so keeping it would record the wrong version.
# Read from each repo's main branch on the Hub on 2026-11-20. The 8B entry is the
# same commit Training pins as BASE_REVISION in training/provenance.py.
MODEL_REVISIONS: dict[str, str] = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
}

_TERMINAL_SQL = ", ".join(f"'{state}'" for state in sorted(TERMINAL_STATES))

# One entry per schema version, each a list of statements. Never edit a shipped
# entry: append a new one. The first uses IF NOT EXISTS because files created
# before versioning already have these tables, at user_version 0.
_MIGRATIONS: list[list[str]] = [
    [
        """CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            request TEXT NOT NULL,
            state_machine_version TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS transitions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES runs(run_id),
            from_state TEXT,
            to_state TEXT NOT NULL,
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS transitions_by_run ON transitions(run_id)",
        # A run ends at most once: the database itself refuses a second terminal row.
        f"""CREATE UNIQUE INDEX IF NOT EXISTS one_terminal_state_per_run ON transitions(run_id)
            WHERE to_state IN ({_TERMINAL_SQL})""",
    ],
    [
        # usage_reported is 0 when a handler crashed or its spend is unknown.
        """CREATE TABLE handler_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES runs(run_id),
            state TEXT NOT NULL,
            elapsed_s REAL NOT NULL,
            usage_reported INTEGER NOT NULL,
            hosted_api_usd REAL NOT NULL,
            gpu_usd REAL NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )""",
        "CREATE INDEX handler_runs_by_run ON handler_runs(run_id)",
    ],
    [
        # What a handler produced, as JSON, saved with the move it led to.
        "ALTER TABLE transitions ADD COLUMN outputs TEXT NOT NULL DEFAULT '{}'",
    ],
    [
        # What a person decided at a waiting state. entered_by is the id of the
        # move that put the run in that state, so a state visited twice (NEEDS_REVIEW
        # after DATA, again later) needs one decision per visit.
        """CREATE TABLE decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES runs(run_id),
            state TEXT NOT NULL,
            entered_by INTEGER NOT NULL REFERENCES transitions(id),
            choice TEXT NOT NULL,
            decided_by TEXT NOT NULL,
            decided_at TEXT NOT NULL,
            note TEXT,
            UNIQUE (run_id, entered_by)
        )""",
    ],
    [
        # One row per call to an agent's model (decision 0009): which model, on
        # which instance, how long it took, and the tokens the server reported.
        # NULL tokens mean the server did not report them, never 0.
        """CREATE TABLE agent_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES runs(run_id),
            state TEXT NOT NULL,
            agent TEXT NOT NULL,
            model TEXT NOT NULL,
            instance TEXT NOT NULL,
            seconds REAL NOT NULL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            error TEXT,
            created_at TEXT NOT NULL
        )""",
        "CREATE INDEX agent_calls_by_run ON agent_calls(run_id)",
    ],
    [
        # When the handler began, on the same wall clock as created_at. NULL on
        # rows saved before this column; those fall back to created_at - elapsed_s.
        "ALTER TABLE handler_runs ADD COLUMN started_at TEXT",
    ],
    [
        # The last time a process said it was still working on a run. One row per
        # run, overwritten on each beat; it is a liveness signal, not a record of
        # what happened (the transitions are). Read only, to report a stalled run.
        """CREATE TABLE heartbeats (
            run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
            beat_at TEXT NOT NULL
        )""",
    ],
]


def _now() -> str:
    """The current time in UTC, as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def _is_number(
    value: object,
) -> bool:
    """True for a finite int or float that is not a bool."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _branches_used(
    from_state: State,
    to_state: State,
) -> int:
    """How many branches a move uses up: two to leave a join, else one."""
    if to_state == State.FAILED:
        return 1
    return BRANCHES_JOINED.get(from_state, 1)


class RunNotFoundError(KeyError):
    """Raised when a run id is not in the database."""


class RunFinishedError(RuntimeError):
    """Raised when something tries to move a run that already ended."""


class MoveRefusedError(ValueError):
    """Raised when a move is legal in the table but wrong for this run right now.

    Like IllegalTransitionError, this is the caller's fault. Any other error
    from the database is a platform problem, such as a locked or full file.
    """


class DecisionRefusedError(ValueError):
    """Raised when a decision cannot be saved: wrong state, bad choice, no name, or a repeat."""


class RunVersionError(RuntimeError):
    """Raised when a run started under a different state machine version."""


class SchemaVersionError(RuntimeError):
    """Raised when the database file is newer than this code."""


@dataclass(frozen=True)
class Usage:
    """What one handler run spent. All zero is a real zero, not "unknown"."""

    hosted_api_usd: float = 0.0
    gpu_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    def problem(self) -> str | None:
        """Why this usage cannot be saved, or None if it can."""
        for name in ("hosted_api_usd", "gpu_usd"):
            value = getattr(self, name)
            if not _is_number(value) or value < 0:
                return f"{name} must be a finite number of at least 0, got {value!r}"
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < 2**63:
                return f"{name} must be a whole number from 0 to 2**63 - 1, got {value!r}"
        return None


@dataclass(frozen=True)
class AgentCall:
    """One call to an agent's model, as Platform saw it (decision 0009, hard rule 8).

    model is the client's name, "<model>@<revision>, <quantization>", as
    configured; the server is not asked to confirm it. instance names the
    machine that served it. seconds is wall time on a monotonic clock, failed
    calls included. A token count the server did not report is None, never 0.
    error is set when the call raised; its tokens are then None.
    """

    run_id: str
    state: State
    agent: str
    model: str
    instance: str
    seconds: float
    input_tokens: int | None
    output_tokens: int | None
    error: str | None = None
    created_at: str = ""

    def problem(self) -> str | None:
        """Why this call cannot be saved, or None if it can."""
        for name in ("run_id", "agent", "model", "instance"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                return f"{name} must be a non-empty string, got {value!r}"
        if not isinstance(self.state, State):
            return f"state must be a State, got {self.state!r}"
        if not _is_number(self.seconds) or self.seconds < 0:
            return f"seconds must be a finite number of at least 0, got {self.seconds!r}"
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < 2**63:
                return f"{name} must be None or a whole number from 0 to 2**63 - 1, got {value!r}"
        if self.error is not None and (not isinstance(self.error, str) or not self.error.strip()):
            return f"error must be None or a non-empty string, got {self.error!r}"
        if self.error is not None and (self.input_tokens, self.output_tokens) != (None, None):
            return "a call that raised has no reported tokens: both must be None"
        return None


@dataclass(frozen=True)
class SpendTotals:
    """Time and money for a group of handler runs."""

    elapsed_s: float = 0.0
    hosted_api_usd: float = 0.0
    gpu_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_usd(self) -> float:
        """Hosted API and GPU spend together."""
        return self.hosted_api_usd + self.gpu_usd


@dataclass(frozen=True)
class StateSpend:
    """One state's share of a run: its handler runs, and what they cost."""

    totals: SpendTotals
    handler_runs: int
    unreported_handler_runs: int = 0


@dataclass(frozen=True)
class RunMeasurements:
    """A run's time and cost (plan section 9). Training is always kept separate.

    end_to_end_s covers the whole run, training included, so never compare a run
    that trained with one that imported an adapter on this number. It runs from
    the first move to the later of the last move and the last saved handler run:
    when one branch ends the run, the other branch's handler may still be running,
    and it saves its row after the run's last move. comparison covers every state
    except TRAINING, whose work is in training.

    person_wait_s is the part of end_to_end_s the run spent waiting for a person,
    with no machine work going on (see person_wait_s()). end_to_end_s minus it is
    the run's machine time, the latency number.

    candidate_source is "train", "existing_adapter", or "unknown" if the run never
    saved a config. An existing adapter is never trained, so its training_attempts
    is 0 and its training spend is 0: read it as imported, not as a free training.

    training_attempts counts every move out of TRAINING of a trained candidate. Of the failed ones,
    training_retries counts those retried on the same model and model_switches
    those that moved to a smaller model. requested_model is the model the run
    was asked to use and final_model the one it ended on; they differ after a
    switch, and the summary shows both, so a report cannot hide a switch. Both
    are None before the run has a config.

    by_state splits the same handler runs by state, for states that had at least
    one, and counts how many of each state's handler runs reported no usage. Adding
    up its totals gives comparison plus training, nothing more or less (equal up to
    floating point rounding, since the amounts are added in a different order).

    state_machine_version is the version stored on the run when it was created,
    not the version of this code.
    """

    run_id: str
    end_to_end_s: float
    person_wait_s: float
    comparison: SpendTotals
    training: SpendTotals
    handler_runs: int
    candidate_source: str
    training_attempts: int
    training_retries: int
    model_switches: int
    unreported_usage: list[State]
    requested_model: str | None = None
    final_model: str | None = None
    by_state: dict[State, StateSpend] = field(default_factory=dict)
    state_machine_version: str | None = None

    @property
    def total_usd(self) -> float:
        """Everything the run spent, training included."""
        return self.comparison.total_usd + self.training.total_usd

    @property
    def machine_s(self) -> float:
        """end_to_end_s without the time spent waiting for a person: the latency number."""
        return self.end_to_end_s - self.person_wait_s

    def summary(self) -> str:
        """One line for the logs. Says when the spend is incomplete."""
        unreported = ", ".join(self.unreported_usage) or "none"
        model = self.final_model
        if self.requested_model != self.final_model:
            model = f"{self.requested_model}->{self.final_model}"
        return (
            f"base_model={model} "
            f"end_to_end_s={self.end_to_end_s:.3f} "
            f"person_wait_s={self.person_wait_s:.3f} "
            f"machine_s={self.machine_s:.3f} "
            f"comparison_usd={self.comparison.total_usd:.4f} "
            f"training_usd={self.training.total_usd:.4f} "
            f"training_s={self.training.elapsed_s:.3f} "
            f"handler_runs={self.handler_runs} "
            f"candidate_source={self.candidate_source} "
            f"training_attempts={self.training_attempts} "
            f"training_retries={self.training_retries} "
            f"model_switches={self.model_switches} "
            f"unreported_usage={unreported}"
        )


@dataclass(frozen=True)
class Decision:
    """What a person decided at a waiting state, who they were, and when (UTC)."""

    state: State
    choice: str
    decided_by: str
    decided_at: str
    note: str | None = None


@dataclass(frozen=True)
class RunSummary:
    """One run as run history lists it."""

    run_id: str
    request: str
    created_at: str


@dataclass(frozen=True)
class Transition:
    """One saved move. from_state is None only for the run's first row."""

    run_id: str
    from_state: State | None
    to_state: State
    reason: str
    created_at: str
    outputs: dict[str, Any] = field(default_factory=dict)


def _replay(
    rows: list[Transition],
) -> Iterator[tuple[Transition, Counter[State]]]:
    """Each saved move, with how many branches are in each state just after it.

    A move into a terminal state ends the run: it comes with no branches, and
    the replay stops there. Each move comes with its own copy of the counts.
    """
    branches: Counter[State] = Counter()
    for row in rows:
        if row.to_state in TERMINAL_STATES:
            yield row, Counter()
            return
        if row.from_state is not None:
            branches[row.from_state] -= _branches_used(row.from_state, row.to_state)
        branches[row.to_state] += BRANCHES_STARTED.get(row.to_state, 1)
        yield row, Counter(branches)


def _active(
    rows: list[Transition],
) -> Counter[State]:
    """How many branches are in each state now, replayed from the saved moves."""
    branches: Counter[State] = Counter()
    for _, after in _replay(rows):
        branches = after
    return branches


def _wait_end(
    began: datetime,
    following: Transition,
    handler_starts: Sequence[tuple[State, datetime]],
) -> datetime:
    """When a stretch of waiting ended: the first person's-step handler start in it.

    Once a person decides, that step's handler runs (reading the decision,
    writing the report choice), which is machine work. With two branches at a
    person's step, either handler may start first, so the earliest start of any
    person's-step handler in the stretch ends the wait. A start from an earlier
    visit falls before the stretch began, so it never does. With no start in
    the stretch, the wait ends at the next move.
    """
    end = datetime.fromisoformat(following.created_at)
    starts = [
        start
        for state, start in handler_starts
        if State(state) in WAITING_STATES and began <= start <= end
    ]
    return min(starts, default=end)


def _machine_has_work(
    branches: Counter[State],
) -> bool:
    """True if some branch is in a state where the platform, not a person, acts.

    A branch at a person's step waits for a person. A branch that reached a join
    alone (one of the two branches at AUDIT_RUN) waits for the other branch, so it
    has no work of its own either.
    """
    return any(
        count > 0 and state not in WAITING_STATES and count >= BRANCHES_JOINED.get(state, 1)
        for state, count in branches.items()
    )


def person_wait_s(
    moves: list[Transition],
    handler_starts: Sequence[tuple[State, datetime]] = (),
) -> float:
    """Seconds the run spent waiting for a person, from its saved moves.

    A stretch between two moves counts only when no branch had work the
    platform could do: every branch was at a person's step (AWAITING_APPROVAL,
    NEEDS_REVIEW, REPORT_READY) or waiting at the join for one that was. Training
    that runs while the suite waits for approval is machine time, not waiting.
    The wait lasts until the run moves on, so a decision saved but not yet
    resumed still counts as waiting. A run paused now has no move after its
    last one, so its current wait is not counted, as end_to_end_s does not
    count it either. A wait at a person's step ends where the first
    person's-step handler in it starts, since the handler is machine work.

    Args:
        moves: The run's transitions, oldest first.
        handler_starts: When each handler run began, as (state, timezone-aware
            time), from handler_runs. Without them a wait ends at the next move.

    Returns:
        The seconds, 0.0 for a run that never waited.
    """
    waited = 0.0
    for (move, branches), following in zip(_replay(moves), moves[1:], strict=False):
        if move.to_state in TERMINAL_STATES:
            break  # Needed: the terminal move's empty counts would read as waiting.
        if _machine_has_work(branches):
            continue
        began = datetime.fromisoformat(move.created_at)
        gap = _wait_end(began, following, handler_starts) - began
        # A wall clock stepped back (NTP) would make the gap negative; it waited 0, not less.
        waited += max(gap.total_seconds(), 0.0)
    return waited


def _newest_active(
    rows: list[Transition],
) -> list[State]:
    """The states the run is in now, newest first."""
    active = _active(rows)
    newest_first = dict.fromkeys(row.to_state for row in reversed(rows))
    return [state for state in newest_first if active[state] > 0]


def _visit_id(
    conn: sqlite3.Connection,
    run_id: str,
    state: State,
) -> int:
    """The id of the newest move into a state: the current visit, if the run is in it."""
    row = conn.execute(
        "SELECT MAX(id) FROM transitions WHERE run_id = ? AND to_state = ?", (run_id, state)
    ).fetchone()
    return row[0]


def _decision_row(
    conn: sqlite3.Connection,
    run_id: str,
    entered_by: int,
) -> Decision | None:
    """The decision saved for one visit (identified by the move that began it), or None."""
    row = conn.execute(
        "SELECT state, choice, decided_by, decided_at, note FROM decisions"
        " WHERE run_id = ? AND entered_by = ?",
        (run_id, entered_by),
    ).fetchone()
    if row is None:
        return None
    return Decision(State(row[0]), row[1], row[2], row[3], row[4])


def _add(
    totals: SpendTotals,
    row: tuple,
) -> SpendTotals:
    """Add one handler_runs row (state, elapsed, reported, usd, usd, in, out)."""
    return SpendTotals(
        elapsed_s=totals.elapsed_s + row[1],
        hosted_api_usd=totals.hosted_api_usd + row[3],
        gpu_usd=totals.gpu_usd + row[4],
        input_tokens=totals.input_tokens + row[5],
        output_tokens=totals.output_tokens + row[6],
    )


def _handler_starts(
    rows: list[tuple],
) -> list[tuple[State, datetime]]:
    """When each handler_runs row's handler began (state, elapsed, ..., created_at, started_at).

    started_at as saved; rows from before that column take created_at less elapsed_s.
    """
    return [
        (
            State(row[0]),
            datetime.fromisoformat(row[8])
            if row[8] is not None
            else datetime.fromisoformat(row[7]) - timedelta(seconds=row[1]),
        )
        for row in rows
    ]


def _check_reason(
    reason: str,
) -> None:
    """Raise unless the reason is non-empty text."""
    if not isinstance(reason, str) or not reason.strip():
        raise MoveRefusedError("a transition needs a reason")


def _current_config(
    rows: list["Transition"],
) -> RunConfig | None:
    """The run's config: the latest one a move saved, or None if none has."""
    for row in reversed(rows):
        if CONFIG_KEY in row.outputs:
            return RunConfig.model_validate(row.outputs[CONFIG_KEY])
    return None


def _candidate_source(
    rows: list["Transition"],
) -> str:
    """The run's candidate source ("train" or "existing_adapter"), or "unknown" without a config."""
    config = _current_config(rows)
    return "unknown" if config is None else config.candidate.source


def _check_model_switch(
    config: RunConfig,
    current: RunConfig,
    to_state: State,
) -> None:
    """Raise unless config is current with a smaller base model, on the way to PREFLIGHT.

    The smaller model must carry its own pinned revision from MODEL_REVISIONS.
    """
    fields = RunConfig.model_fields
    changed = {name for name in fields if getattr(config, name) != getattr(current, name)}
    if not changed:
        return
    allowed = {"base_model", "base_revision"}
    if not changed <= allowed:
        raise MoveRefusedError(
            f"bad outputs: {_SWITCHES_MODEL} may change only {sorted(allowed)} in the run "
            f"config, not {sorted(changed - allowed)}"
        )
    if "base_model" not in changed:
        raise MoveRefusedError(
            "bad outputs: base_revision may change only with base_model, in a model switch"
        )
    if to_state is not State.PREFLIGHT:
        raise MoveRefusedError(
            f"bad outputs: a new model must go to PREFLIGHT to be checked, not to {to_state}"
        )
    if current.candidate.source != "train":
        raise MoveRefusedError(
            "bad outputs: an existing adapter belongs to its base model, so it cannot switch"
        )
    if MODELS_BY_SIZE.index(config.base_model) >= MODELS_BY_SIZE.index(current.base_model):
        raise MoveRefusedError(
            f"bad outputs: may switch only to a smaller model, not from "
            f"{current.base_model} to {config.base_model}"
        )
    pinned = MODEL_REVISIONS[config.base_model]
    if config.base_revision != pinned:
        raise MoveRefusedError(
            f"bad outputs: {config.base_model} must use its pinned revision {pinned}, "
            f"not {config.base_revision}"
        )


def _checked_config(
    raw: Any,
    from_state: State,
    to_state: State,
    current: RunConfig | None,
) -> RunConfig:
    """The config a state wrote, if that state may write it and changes only what it may."""
    try:
        config = RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise MoveRefusedError(f"bad outputs: {CONFIG_KEY} is not a RunConfig: {exc}") from None
    if from_state is _SETS_CONFIG and current is None:
        return config
    if from_state is not _SWITCHES_MODEL or current is None:
        raise MoveRefusedError(f"bad outputs: {from_state} may not set the run config")
    _check_model_switch(config, current, to_state)
    return config


def _checked_outputs(
    outputs: Any,
    from_state: State,
    to_state: State,
    current: RunConfig | None,
) -> dict[str, Any]:
    """Outputs as they will be saved, or MoveRefusedError saying what is wrong.

    They must be a dict that reads back unchanged from JSON, so the next state
    sees exactly what this one produced: no NaN, int keys, tuples, or sets. A
    config is saved as the checked RunConfig, not as the raw dict.
    """
    if not isinstance(outputs, dict):
        raise MoveRefusedError(f"bad outputs: a {type(outputs).__name__}, not a dict")
    try:
        same = json.loads(json.dumps(outputs, allow_nan=False)) == outputs
    except (TypeError, ValueError, RecursionError) as exc:
        raise MoveRefusedError(f"bad outputs: not JSON ({type(exc).__name__}: {exc})") from None
    if not same:
        raise MoveRefusedError(
            "bad outputs: they change when saved as JSON (a non-string key or a tuple)"
        )
    if CONFIG_KEY not in outputs:
        return outputs
    config = _checked_config(outputs[CONFIG_KEY], from_state, to_state, current)
    return {**outputs, CONFIG_KEY: config.model_dump(mode="json")}


def _insert(
    conn: sqlite3.Connection,
    run_id: str,
    from_state: State,
    to_state: State,
    reason: str,
    outputs: dict[str, Any] | None = None,
) -> None:
    """Save one move on an open transaction. Outputs must already be checked."""
    conn.execute(
        "INSERT INTO transitions (run_id, from_state, to_state, reason, created_at, outputs)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, from_state, to_state, reason, _now(), json.dumps(outputs or {})),
    )


class RunDatabase:
    """Saves runs and their transitions to a SQLite file.

    The eval branch runs in parallel with training, so two threads may save at
    the same time. Each check-then-save step runs in one write transaction.
    """

    def __init__(
        self,
        path: Path,
        lock_timeout_s: float = 5.0,
    ) -> None:
        """Open the database file, creating it and its tables if needed.

        Args:
            path: Where the SQLite file lives.
            lock_timeout_s: How long a write waits for another writer before
                raising sqlite3.OperationalError ("database is locked").
        """
        self.path = path
        self.lock_timeout_s = lock_timeout_s
        path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    @contextmanager
    def _connect(
        self,
        write: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        """Open a fresh connection, and close it after use.

        One connection per call keeps threads from sharing one. With write=True,
        everything inside runs in one BEGIN IMMEDIATE transaction: other writers
        wait until it commits, so a check and its save cannot be split.
        """
        conn = sqlite3.connect(self.path, isolation_level=None, timeout=self.lock_timeout_s)
        try:
            if not write:
                yield conn
                return
            # Outside the rollback below: if BEGIN fails (the database is
            # locked), no transaction is open, and that error must surface.
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                # Some errors (a full disk) make SQLite roll back by itself; a
                # second ROLLBACK would raise and hide the real error.
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def _migrate(self) -> None:
        """Apply the migrations this file has not had yet, all or none.

        Raises:
            SchemaVersionError: If the file was written by newer code.
        """
        with self._connect(write=True) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > len(_MIGRATIONS):
                raise SchemaVersionError(
                    f"{self.path} has schema {version}; this code knows {len(_MIGRATIONS)}"
                )
            for statements in _MIGRATIONS[version:]:
                for statement in statements:
                    conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {len(_MIGRATIONS)}")

    def create_run(
        self,
        request: str,
    ) -> str:
        """Start a new run in the REQUEST state.

        Args:
            request: The developer's request, as they wrote it.

        Returns:
            The new run's id.
        """
        run_id = uuid.uuid4().hex
        now = _now()
        with self._connect(write=True) as conn:
            conn.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?)",
                (run_id, request, STATE_MACHINE_VERSION, now),
            )
            conn.execute(
                "INSERT INTO transitions (run_id, from_state, to_state, reason, created_at)"
                " VALUES (?, NULL, ?, ?, ?)",
                (run_id, State.REQUEST, "run created", now),
            )
        logger.info(f"run {run_id}: created")
        return run_id

    def record_transition(
        self,
        run_id: str,
        from_state: State,
        to_state: State,
        reason: str,
        outputs: dict[str, Any] | None = None,
    ) -> None:
        """Save one move and what its state produced, after checking the move is allowed.

        Args:
            run_id: The run that is moving.
            from_state: The state it is leaving. The run must be in it now.
            to_state: The state it is entering.
            reason: Why it moved. Must not be empty.
            outputs: What the state produced: a dict that reads back unchanged
                from JSON. A run config under CONFIG_KEY only from REQUEST, or
                from TRAINING_FAILED switching to a smaller base_model on the way
                to PREFLIGHT, for a trained candidate. Saved in the same
                transaction, so a run's record shows what each move was based on.

        Raises:
            RunNotFoundError: If the run does not exist.
            RunVersionError: If the run started under another state machine version.
            RunFinishedError: If the run already reached a terminal state.
            IllegalTransitionError: If the move is not legal.
            MoveRefusedError: If the reason is empty, the run is not in from_state
                now, a join is left before every branch arrived, a branch is
                started twice, or the outputs are bad (the message starts with
                "bad outputs").
        """
        _check_reason(reason)
        check_transition(from_state, to_state)
        with self._connect(write=True) as conn:
            self._check_move(conn, run_id, from_state, to_state)
            current = _current_config(self._rows(conn, run_id))
            saved = _checked_outputs(
                {} if outputs is None else outputs, from_state, to_state, current
            )
            _insert(conn, run_id, from_state, to_state, reason, saved)
        logger.info(f"run {run_id}: {from_state} -> {to_state} ({reason!r})")

    def start_branches(
        self,
        run_id: str,
    ) -> None:
        """Move a run out of CONFIGURED into both branches, both moves or neither.

        Args:
            run_id: The run to start.

        Raises:
            RunNotFoundError: If the run does not exist.
            RunVersionError: If the run started under another state machine version.
            RunFinishedError: If the run ended first, for example by a cancel.
            MoveRefusedError: If the run is not in CONFIGURED, or already started.
        """
        moves = (
            (State.PREFLIGHT, "start training branch"),
            (State.SUITE_CHECK, "start eval branch"),
        )
        with self._connect(write=True) as conn:
            for to_state, reason in moves:
                self._check_move(conn, run_id, State.CONFIGURED, to_state)
                _insert(conn, run_id, State.CONFIGURED, to_state, reason)
        logger.info(f"run {run_id}: started both branches")

    def fail_run(
        self,
        run_id: str,
        reason: str,
        from_state: State | None = None,
    ) -> Transition | None:
        """End a run in FAILED, choosing the state and saving in one transaction.

        Args:
            run_id: The run to end.
            reason: Why it failed. Must not be empty.
            from_state: The state to fail from, if the run is in it. Otherwise,
                or if not given, the newest state the run is in.

        Returns:
            The saved move, or None if the run had already ended.

        Raises:
            RunNotFoundError: If the run does not exist.
            MoveRefusedError: If the reason is empty.
        """
        _check_reason(reason)
        with self._connect(write=True) as conn:
            # No version check: FAILED is legal from every state in every version,
            # so a run an older version left unfinished can still end.
            rows = self._rows(conn, run_id)
            active = _newest_active(rows)
            if not active:
                return None
            leaving = from_state if from_state in active else active[0]
            _insert(conn, run_id, leaving, State.FAILED, reason)
            ended = self._rows(conn, run_id)[-1]
        logger.info(f"run {run_id}: {leaving} -> FAILED ({reason!r})")
        return ended

    def record_handler_run(
        self,
        run_id: str,
        state: State,
        elapsed_s: float,
        usage: Usage | None,
        started_at: datetime | None = None,
    ) -> None:
        """Save one handler run's time and spend. Allowed after the run ended.

        Args:
            run_id: The run the handler worked on.
            state: The state whose handler ran.
            elapsed_s: How long it took, from a monotonic clock.
            usage: What it spent, or None if that is unknown.
            started_at: When the handler began, timezone-aware, on the clock
                created_at uses. None if unknown; person_wait_s then takes
                created_at - elapsed_s.

        Raises:
            RunNotFoundError: If the run does not exist.
            ValueError: If elapsed_s, usage or started_at is not valid.
        """
        if not _is_number(elapsed_s) or elapsed_s < 0:
            raise ValueError(f"elapsed_s must be a finite number of at least 0, got {elapsed_s!r}")
        if started_at is not None and (
            not isinstance(started_at, datetime) or started_at.utcoffset() is None
        ):
            raise ValueError(f"started_at must be a timezone-aware datetime, got {started_at!r}")
        spent = usage or Usage()
        problem = spent.problem()
        if problem:
            raise ValueError(problem)
        with self._connect(write=True) as conn:
            if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
                raise RunNotFoundError(run_id)
            conn.execute(
                "INSERT INTO handler_runs (run_id, state, elapsed_s, usage_reported,"
                " hosted_api_usd, gpu_usd, input_tokens, output_tokens, created_at,"
                " started_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    state,
                    elapsed_s,
                    usage is not None,
                    spent.hosted_api_usd,
                    spent.gpu_usd,
                    spent.input_tokens,
                    spent.output_tokens,
                    _now(),
                    started_at.astimezone(UTC).isoformat() if started_at else None,
                ),
            )

    def record_agent_call(
        self,
        call: AgentCall,
    ) -> None:
        """Save one call to an agent's model. Allowed after the run ended.

        Args:
            call: The call. Its created_at is ignored; the database stamps the time.

        Raises:
            RunNotFoundError: If the run does not exist.
            ValueError: If a field is not valid (AgentCall.problem).
        """
        problem = call.problem()
        if problem:
            raise ValueError(problem)
        with self._connect(write=True) as conn:
            found = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (call.run_id,)).fetchone()
            if found is None:
                raise RunNotFoundError(call.run_id)
            conn.execute(
                "INSERT INTO agent_calls (run_id, state, agent, model, instance, seconds,"
                " input_tokens, output_tokens, error, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    call.run_id,
                    call.state,
                    call.agent,
                    call.model,
                    call.instance,
                    call.seconds,
                    call.input_tokens,
                    call.output_tokens,
                    call.error,
                    _now(),
                ),
            )

    def handler_windows(
        self,
        run_id: str,
    ) -> list[tuple[State, datetime, datetime]]:
        """Each handler run's state, start and end (UTC), oldest first.

        The start is started_at as saved, or created_at less elapsed_s for rows
        saved before that column; the end is created_at, when the run was saved.
        An agent call inside a window was made by that handler run, whose
        saved usage prices it.

        Args:
            run_id: The run to read.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT state, elapsed_s, created_at, started_at FROM handler_runs"
                " WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
        windows = []
        for state, elapsed_s, created_at, started_at in rows:
            end = datetime.fromisoformat(created_at)
            start = (
                datetime.fromisoformat(started_at)
                if started_at is not None
                else end - timedelta(seconds=elapsed_s)
            )
            windows.append((State(state), start, end))
        return windows

    def agent_calls(
        self,
        run_id: str,
    ) -> list[AgentCall]:
        """Every call to an agent's model the run made, oldest first, failed ones included.

        Args:
            run_id: The run to read.

        Raises:
            RunNotFoundError: If the run does not exist.
        """
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
                raise RunNotFoundError(run_id)
            rows = conn.execute(
                "SELECT run_id, state, agent, model, instance, seconds, input_tokens,"
                " output_tokens, error, created_at FROM agent_calls WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
        return [AgentCall(row[0], State(row[1]), *row[2:]) for row in rows]

    def record_heartbeat(
        self,
        run_id: str,
    ) -> None:
        """Save that a process is still working on the run, now. Overwrites the last beat.

        Args:
            run_id: The run being worked on.

        Raises:
            RunNotFoundError: If the run does not exist.
        """
        with self._connect(write=True) as conn:
            if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
                raise RunNotFoundError(run_id)
            conn.execute(
                "INSERT INTO heartbeats (run_id, beat_at) VALUES (?, ?)"
                " ON CONFLICT(run_id) DO UPDATE SET beat_at = excluded.beat_at",
                (run_id, _now()),
            )

    def last_heartbeat(
        self,
        run_id: str,
    ) -> str | None:
        """When a process last said it was working on the run (ISO 8601), or None if never.

        Args:
            run_id: The run to read.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT beat_at FROM heartbeats WHERE run_id = ?", (run_id,)
            ).fetchone()
        return None if row is None else row[0]

    def spent_usd(
        self,
        run_id: str,
    ) -> float:
        """Everything the run has spent so far, for the budget ceiling.

        Args:
            run_id: The run to read.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(hosted_api_usd + gpu_usd), 0) FROM handler_runs"
                " WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return row[0]

    def measurements(
        self,
        run_id: str,
    ) -> RunMeasurements:
        """The run's time and cost so far, with training kept separate.

        Args:
            run_id: The run to read.

        Raises:
            RunNotFoundError: If the run does not exist.
        """
        with self._connect() as conn:
            moves = self._rows(conn, run_id)
            rows = conn.execute(
                "SELECT state, elapsed_s, usage_reported, hosted_api_usd, gpu_usd,"
                " input_tokens, output_tokens, created_at, started_at"
                " FROM handler_runs WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
            stored_version = conn.execute(
                "SELECT state_machine_version FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
        comparison, training = SpendTotals(), SpendTotals()
        by_state: dict[State, StateSpend] = {}
        for row in rows:
            state = State(row[0])
            before = by_state.get(state, StateSpend(SpendTotals(), 0))
            by_state[state] = StateSpend(
                _add(before.totals, row),
                before.handler_runs + 1,
                before.unreported_handler_runs + (not row[2]),
            )
            if State(row[0]) in BILLED_AS_TRAINING:
                training = _add(training, row)
            else:
                comparison = _add(comparison, row)
        models = [
            RunConfig.model_validate(move.outputs[CONFIG_KEY]).base_model
            for move in moves
            if CONFIG_KEY in move.outputs
        ]
        source = _candidate_source(moves)
        first = datetime.fromisoformat(moves[0].created_at)
        # Both columns are written by _now(), so they are comparable.
        last = max(
            [datetime.fromisoformat(moves[-1].created_at)]
            + [datetime.fromisoformat(row[7]) for row in rows]
        )
        return RunMeasurements(
            run_id=run_id,
            end_to_end_s=(last - first).total_seconds(),
            person_wait_s=person_wait_s(moves, _handler_starts(rows)),
            comparison=comparison,
            training=training,
            handler_runs=len(rows),
            candidate_source=source,
            training_attempts=sum(
                move.from_state is State.TRAINING and source != "existing_adapter" for move in moves
            ),
            training_retries=sum(
                (move.from_state, move.to_state) == (State.TRAINING_FAILED, State.TRAINING)
                for move in moves
            ),
            model_switches=sum(
                (move.from_state, move.to_state) == (State.TRAINING_FAILED, State.PREFLIGHT)
                for move in moves
            ),
            unreported_usage=[State(row[0]) for row in rows if not row[2]],
            requested_model=models[0] if models else None,
            final_model=models[-1] if models else None,
            by_state=by_state,
            state_machine_version=stored_version,
        )

    def transitions(
        self,
        run_id: str,
    ) -> list[Transition]:
        """Every saved move for a run, oldest first.

        Args:
            run_id: The run to read.

        Raises:
            RunNotFoundError: If the run does not exist.
        """
        with self._connect() as conn:
            return self._rows(conn, run_id)

    def active_states(
        self,
        run_id: str,
    ) -> list[State]:
        """The states the run is in now, newest first. Empty once it has ended.

        Args:
            run_id: The run to read.
        """
        return _newest_active(self.transitions(run_id))

    def record_decision(
        self,
        run_id: str,
        state: State,
        choice: str,
        decided_by: str,
        note: str | None = None,
    ) -> Decision:
        """Save a person's decision at a waiting state, with who decided and when.

        The decision is for the run's current visit to that state. It does not
        move the run: resume_run does, after checking the handler agrees.

        Args:
            run_id: The run waiting for the decision.
            state: The waiting state being decided (a key of WAITING_STATES).
            choice: One of the choices WAITING_STATES allows for that state.
            decided_by: Who decided. Must not be blank.
            note: Optional free text saved with the decision.

        Returns:
            The saved decision, with its UTC timestamp.

        Raises:
            RunNotFoundError: If the run does not exist.
            RunFinishedError: If the run already ended.
            DecisionRefusedError: If decided_by is blank, the run is not waiting
                in that state now, the choice is not allowed there, or this
                visit already has a decision.
        """
        if not isinstance(decided_by, str) or not decided_by.strip():
            raise DecisionRefusedError("a decision needs the name of who decided")
        if note is not None and not isinstance(note, str):
            raise DecisionRefusedError("a decision note must be text or None")
        with self._connect(write=True) as conn:
            self._check_version(conn, run_id)
            rows = self._rows(conn, run_id)
            finished = [row for row in rows if row.to_state in TERMINAL_STATES]
            if finished:
                raise RunFinishedError(f"run {run_id} already ended in {finished[0].to_state}")
            if state not in _newest_active(rows) or state not in WAITING_STATES:
                raise DecisionRefusedError(f"run {run_id} is not waiting in {state}")
            if choice not in WAITING_STATES[state]:
                allowed = sorted(WAITING_STATES[state])
                raise DecisionRefusedError(f"{choice!r} is not a choice at {state}; use {allowed}")
            entered_by = _visit_id(conn, run_id, state)
            if _decision_row(conn, run_id, entered_by) is not None:
                raise DecisionRefusedError(f"run {run_id} already has a decision at {state}")
            decided_at = _now()
            conn.execute(
                "INSERT INTO decisions"
                " (run_id, state, entered_by, choice, decided_by, decided_at, note)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, state, entered_by, choice, decided_by.strip(), decided_at, note),
            )
        logger.info(f"run {run_id}: {state} decided {choice!r} by {decided_by.strip()!r}")
        return Decision(State(state), choice, decided_by.strip(), decided_at, note)

    def decision_for(
        self,
        run_id: str,
        state: State,
    ) -> Decision | None:
        """The decision for the run's current visit to a state, or None if there is none.

        Args:
            run_id: The run to read.
            state: The state to look at.

        Raises:
            RunNotFoundError: If the run does not exist.
        """
        with self._connect() as conn:
            if state not in _newest_active(self._rows(conn, run_id)):
                return None
            return _decision_row(conn, run_id, _visit_id(conn, run_id, state))

    def request_for(
        self,
        run_id: str,
    ) -> str:
        """The request the run was created with.

        Args:
            run_id: The run to read.

        Raises:
            RunNotFoundError: If the run does not exist.
        """
        with self._connect() as conn:
            row = conn.execute("SELECT request FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return row[0]

    def runs(
        self,
        limit: int | None,
        unfinished: bool = False,
    ) -> list[RunSummary]:
        """The newest runs first, at most limit of them.

        Args:
            limit: Most runs to return, at least 1. None returns every run.
            unfinished: If True, only runs with no terminal state yet.

        Raises:
            ValueError: If limit is not None or a whole number of at least 1.
        """
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"limit must be a whole number of at least 1, got {limit!r}")
        where = (
            "WHERE run_id NOT IN "
            f"(SELECT run_id FROM transitions WHERE to_state IN ({_TERMINAL_SQL})) "
            if unfinished
            else ""
        )
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT run_id, request, created_at FROM runs {where}"
                "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (-1 if limit is None else limit,),
            ).fetchall()
        return [RunSummary(*row) for row in rows]

    def waiting_states(
        self,
        run_id: str,
    ) -> list[State]:
        """The states in WAITING_STATES the run is in now, newest first. Empty once it ended.

        Args:
            run_id: The run to read.

        Raises:
            RunNotFoundError: If the run does not exist.
        """
        return [state for state in self.active_states(run_id) if state in WAITING_STATES]

    def branches_in(
        self,
        run_id: str,
        state: State,
    ) -> int:
        """How many branches are in a state now (0 once the run has ended).

        Args:
            run_id: The run to read.
            state: The state to count.

        Raises:
            RunNotFoundError: If the run does not exist.
        """
        return _active(self.transitions(run_id))[state]

    def terminal_state(
        self,
        run_id: str,
    ) -> Transition | None:
        """The move that ended the run, or None if it is still going.

        Args:
            run_id: The run to read.
        """
        for row in self.transitions(run_id):
            if row.to_state in TERMINAL_STATES:
                return row
        return None

    def _check_version(
        self,
        conn: sqlite3.Connection,
        run_id: str,
    ) -> None:
        """Raise unless the run exists and started under this state machine version."""
        row = conn.execute(
            "SELECT state_machine_version FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        if row[0] != STATE_MACHINE_VERSION:
            raise RunVersionError(
                f"run {run_id} started under state machine {row[0]}; "
                f"this code is {STATE_MACHINE_VERSION}"
            )

    def _check_move(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        from_state: State,
        to_state: State,
    ) -> None:
        """Raise unless the run can make this move now. Runs inside the write transaction."""
        self._check_version(conn, run_id)
        rows = self._rows(conn, run_id)
        finished = [row for row in rows if row.to_state in TERMINAL_STATES]
        if finished:
            raise RunFinishedError(f"run {run_id} already ended in {finished[0].to_state}")
        active = _active(rows)[from_state]
        if active < 1:
            raise MoveRefusedError(f"run {run_id} is not in {from_state}")
        if active < _branches_used(from_state, to_state):
            raise MoveRefusedError(
                f"run {run_id} cannot leave {from_state} until both branches arrive"
            )
        if from_state in BRANCHES_STARTED and any(
            (row.from_state, row.to_state) == (from_state, to_state) for row in rows
        ):
            raise MoveRefusedError(f"run {run_id} already started the {to_state} branch")

    def _rows(
        self,
        conn: sqlite3.Connection,
        run_id: str,
    ) -> list[Transition]:
        """Read a run's transitions on an open connection."""
        if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
            raise RunNotFoundError(run_id)
        cursor = conn.execute(
            "SELECT run_id, from_state, to_state, reason, created_at, outputs FROM transitions"
            " WHERE run_id = ? ORDER BY id",
            (run_id,),
        )
        return [
            Transition(
                run_id=row[0],
                from_state=State(row[1]) if row[1] is not None else None,
                to_state=State(row[2]),
                reason=row[3],
                created_at=row[4],
                outputs=json.loads(row[5]),
            )
            for row in cursor
        ]
