"""The run database: one row per run, one row per transition.

SQLite from the standard library, stored in one file. Every transition is saved
with its timestamp and reason before the run moves on (hard rule 1). The
database checks each transition against the state machine itself, so an illegal
move cannot be saved even by code that skips the graph.

A run can be in two states at once, one per branch. A move must leave a state
the run is in now, not one it left earlier, so no state can be skipped or
replayed. Each check and its save happen in one SQLite transaction, so two
writers (threads, or the CLI and the web service) cannot both end a run.
"""

import logging
import sqlite3
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from tunecheck.platform.states import (
    BRANCHES_JOINED,
    BRANCHES_STARTED,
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
CREATE INDEX IF NOT EXISTS transitions_by_run ON transitions(run_id);
-- A run ends at most once: the database itself refuses a second terminal row.
CREATE UNIQUE INDEX IF NOT EXISTS one_terminal_state_per_run ON transitions(run_id)
    WHERE to_state IN ('DONE', 'REJECTED', 'BLOCKED', 'FAILED');
"""


def _now() -> str:
    """The current time in UTC, as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def _branches_used(
    from_state: State,
    to_state: State,
) -> int:
    """How many branches a move uses up: two to leave a join, else one."""
    if to_state is State.FAILED:
        return 1
    return BRANCHES_JOINED.get(from_state, 1)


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


def _active(
    rows: list[Transition],
) -> Counter[State]:
    """How many branches are in each state now, replayed from the saved moves."""
    branches: Counter[State] = Counter()
    for row in rows:
        if row.to_state in TERMINAL_STATES:
            return Counter()
        if row.from_state is not None:
            branches[row.from_state] -= _branches_used(row.from_state, row.to_state)
        branches[row.to_state] += BRANCHES_STARTED.get(row.to_state, 1)
    return branches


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
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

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
    ) -> None:
        """Save one move, after checking that it is allowed.

        Args:
            run_id: The run that is moving.
            from_state: The state it is leaving. The run must be in it now.
            to_state: The state it is entering.
            reason: Why it moved. Must not be empty.

        Raises:
            RunNotFoundError: If the run does not exist.
            RunFinishedError: If the run already reached a terminal state.
            IllegalTransitionError: If the move is not legal.
            ValueError: If the reason is empty, the run is not in from_state now, a
                join is left before every branch arrived, or a branch is
                started twice.
        """
        if not reason.strip():
            raise ValueError("a transition needs a reason")
        check_transition(from_state, to_state)
        with self._connect(write=True) as conn:
            rows = self._rows(conn, run_id)
            finished = [row for row in rows if row.to_state in TERMINAL_STATES]
            if finished:
                raise RunFinishedError(f"run {run_id} already ended in {finished[0].to_state}")
            active = _active(rows)[from_state]
            if active < 1:
                raise ValueError(f"run {run_id} is not in {from_state}")
            if active < _branches_used(from_state, to_state):
                raise ValueError(
                    f"run {run_id} cannot leave {from_state} until both branches arrive"
                )
            if from_state in BRANCHES_STARTED and any(
                (row.from_state, row.to_state) == (from_state, to_state) for row in rows
            ):
                raise ValueError(f"run {run_id} already started the {to_state} branch")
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

    def active_states(
        self,
        run_id: str,
    ) -> list[State]:
        """The states the run is in now, newest first. Empty once it has ended.

        Args:
            run_id: The run to read.
        """
        rows = self.transitions(run_id)
        active = _active(rows)
        newest_first = dict.fromkeys(row.to_state for row in reversed(rows))
        return [state for state in newest_first if active[state] > 0]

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
