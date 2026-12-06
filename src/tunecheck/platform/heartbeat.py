"""Tell a run that is working from one whose process died.

A run whose process died (a closed terminal, a dropped SSH session) stays `running`
in the database forever, because nothing writes the move that would end it. While a
handler works, `beating` saves a heartbeat to the run database every few seconds
from a background thread. `stall_report` reads it back: a run that is not ended, is
not waiting for a person, and has shown no sign of life for longer than a limit is
reported as stalled.

This is read-only. Reporting a stall never moves, ends or resumes the run: the
person decides, and a FAILED run is never resumed (a new run starts instead). A
heartbeat says a process was alive, not that the run is making progress, so a
handler stuck in a loop still beats. The step and budget ceilings catch that.
"""

import logging
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from tunecheck.platform.database import RunDatabase

logger = logging.getLogger(__name__)

# Seconds between heartbeats while a handler works.
HEARTBEAT_INTERVAL_S: float = 30.0
# Seconds of silence after which a running run is reported as stalled: more than
# several missed beats, so one slow database write does not raise a false alarm.
STALL_AFTER_S: float = 300.0


def _check_seconds(
    name: str,
    value: Any,
) -> None:
    """Raise ValueError unless value is a finite number above 0."""
    ok = isinstance(value, int | float) and not isinstance(value, bool)
    if not ok or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a number of seconds above 0, got {value!r}")


@contextmanager
def beating(
    db: RunDatabase,
    run_id: str,
    interval_s: float = HEARTBEAT_INTERVAL_S,
) -> Iterator[None]:
    """Save a heartbeat now, and every interval_s until the block ends.

    A beat that cannot be saved is logged and the work goes on: a missing beat can
    only make the run look stalled, never change what it does.

    Args:
        db: The run database.
        run_id: The run being worked on.
        interval_s: Seconds between beats, above 0.

    Raises:
        ValueError: If interval_s is out of range.
    """
    _check_seconds("interval_s", interval_s)
    stop = threading.Event()

    def beat() -> None:
        try:
            db.record_heartbeat(run_id)
        except Exception:
            logger.exception(f"run {run_id}: could not save a heartbeat")

    def loop() -> None:
        while not stop.wait(interval_s):
            beat()

    beat()
    thread = threading.Thread(target=loop, name=f"heartbeat-{run_id}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _parse(
    stamp: str,
) -> datetime:
    """An ISO 8601 stamp the database wrote, as a UTC time."""
    when = datetime.fromisoformat(stamp)
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def stall_report(
    db: RunDatabase,
    run_id: str,
    stall_after_s: float = STALL_AFTER_S,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Whether a run that looks to be running has gone quiet.

    The last sign of life is the newer of the last heartbeat and the last saved
    move. Call it only for a run whose status is "running": an ended run, or one
    waiting for a person, is not stalled however old its last move is.

    Args:
        db: The run database.
        run_id: The run to read.
        stall_after_s: Seconds of silence after which the run is stalled, above 0.
        now: The time to compare with. Defaults to the current time (tests pass one).

    Returns:
        stalled (bool), last_heartbeat (ISO text or None if the run never beat),
        last_move_at, and silent_s, the seconds since the last sign of life.

    Raises:
        ValueError: If stall_after_s is out of range.
        RunNotFoundError: If the run does not exist.
    """
    _check_seconds("stall_after_s", stall_after_s)
    moves = db.transitions(run_id)
    last_move = moves[-1].created_at
    beat = db.last_heartbeat(run_id)
    seen = max(_parse(last_move), _parse(beat)) if beat else _parse(last_move)
    silent_s = max(0.0, ((now or datetime.now(UTC)) - seen).total_seconds())
    return {
        "stalled": silent_s > stall_after_s,
        "last_heartbeat": beat,
        "last_move_at": last_move,
        "silent_s": round(silent_s, 1),
        "stall_after_s": stall_after_s,
    }
