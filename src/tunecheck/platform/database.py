"""The run database: one row per run, one row per transition.

SQLite from the standard library, stored in one file. Every transition is saved
with its timestamp and reason before the run moves on (hard rule 1). The
database checks each transition against the state machine itself, so an illegal
move cannot be saved even by code that skips the graph.
"""

import logging
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from tunecheck.platform.states import (
    STATE_MACHINE_VERSION,
    TERMINAL_STATES,
    State,
    check_transition,
)

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    request TEXT NOT NULL,
    state_machine_version TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    from_state TEXT,
    to_state TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    """The current time in UTC, as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


class RunNotFoundError(KeyError):
    """Raised when a run id is not in the database."""


class RunFinishedError(RuntimeError):
    """Raised when something tries to move a run that already ended."""


@dataclass(frozen=True)
class Transition:
    """One saved move. from_state is None only for the run's first row."""

    run_id: str
    from_state: State | None
    to_state: State
    reason: str
    created_at: str


class RunDatabase:
    """Saves runs and their transitions to a SQLite file.

    The eval branch runs in parallel with training, so two threads may save at
    the same time. A lock makes each check-then-save step happen as one unit.
    """

    def __init__(
        self,
        path: Path,
    ) -> None:
        """Open the database file, creating it and its tables if needed.

        Args:
            path: Where the SQLite file lives.
        """
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        """Open a fresh connection. One per call keeps threads from sharing one."""
        return sqlite3.connect(self.path)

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
        with self._lock, self._connect() as conn:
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
    ) -> None:
        """Save one move, after checking that it is allowed.

        Args:
            run_id: The run that is moving.
            from_state: The state it is leaving. The run must have entered it.
            to_state: The state it is entering.
            reason: Why it moved. Must not be empty.

        Raises:
            RunNotFoundError: If the run does not exist.
            RunFinishedError: If the run already reached a terminal state.
            IllegalTransitionError: If the move is not legal.
            ValueError: If the reason is empty, or the run never entered from_state.
        """
        if not reason.strip():
            raise ValueError("a transition needs a reason")
        check_transition(from_state, to_state)
        with self._lock, self._connect() as conn:
            rows = self._rows(conn, run_id)
            finished = [row for row in rows if row.to_state in TERMINAL_STATES]
            if finished:
                raise RunFinishedError(f"run {run_id} already ended in {finished[0].to_state}")
            if from_state not in {row.to_state for row in rows}:
                raise ValueError(f"run {run_id} never entered {from_state}")
            conn.execute(
                "INSERT INTO transitions (run_id, from_state, to_state, reason, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (run_id, from_state, to_state, reason, _now()),
            )
        logger.info(f"run {run_id}: {from_state} -> {to_state} ({reason})")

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

    def _rows(
        self,
        conn: sqlite3.Connection,
        run_id: str,
    ) -> list[Transition]:
        """Read a run's transitions on an open connection."""
        if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
            raise RunNotFoundError(run_id)
        cursor = conn.execute(
            "SELECT run_id, from_state, to_state, reason, created_at FROM transitions"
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
            )
            for row in cursor
        ]
