"""The partial file: an arm's finished cases, written as they finish so a crash loses none.

Line 1 is a header: the arm's RunConditions and when it started. It is written
whole or not at all. Every later line is one of two kinds, appended as it
happens:

- a finished case, its episode and its score. A case never gets two of these.
- a server error: one attempt at a case that the model server failed. It
  finishes nothing, so a resume runs the case again, and counts these to stop
  retrying a case the server keeps failing on.

A crash can cut only the last append short, and reading leaves that cut tail
out. Files from before server-error lines existed read as having none.
"""

import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from tunecheck.contracts import Episode, ScoreRecord
from tunecheck.sandbox.conditions import RunConditions

logger = logging.getLogger(__name__)


def _append_line(
    path: Path,
    line: str,
) -> None:
    """Append one line to an existing file; never create it, since it would have no header."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_APPEND), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


class _HeaderLine(BaseModel):
    """Line 1: how the arm runs, and when its first attempt started."""

    model_config = ConfigDict(extra="forbid")

    conditions: RunConditions
    started_at: datetime


class _CaseLine(BaseModel):
    """A later line: one finished case."""

    model_config = ConfigDict(extra="forbid")

    episode: Episode
    score: ScoreRecord


class ServerErrorAttempt(BaseModel):
    """One attempt at a case that ended in a ModelServerError, so no episode came of it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    failed_at: datetime
    error: str  # "ModelServerError: <message>", as the episode error field is written.


class _ServerErrorLine(BaseModel):
    """A later line: one attempt the model server failed. It finishes no case."""

    model_config = ConfigDict(extra="forbid")

    server_error: ServerErrorAttempt


# Both kinds forbid extra fields, so a line can match only one of them.
_LATER_LINE = TypeAdapter(_CaseLine | _ServerErrorLine)


@dataclass(frozen=True)
class Partial:
    """What a partial file holds."""

    conditions: RunConditions
    started_at: datetime
    cases: list[tuple[Episode, ScoreRecord]]
    server_errors: list[ServerErrorAttempt]
    whole_lines_size: int  # Bytes of whole lines; anything after is an append a crash cut short.


def start_partial(
    path: Path,
    conditions: RunConditions,
    started_at: datetime,
) -> None:
    """Create a partial file holding only its header line.

    The header is written to a temporary file that is then renamed into place,
    so a crash leaves either the whole header or no partial file at all.

    Args:
        path: The file to create. It must not exist yet; its folder is created.
        conditions: How the arm runs.
        started_at: When the arm started.
    """
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    line = _HeaderLine(conditions=conditions, started_at=started_at).model_dump_json()
    temporary.write_text(line + "\n", encoding="utf-8")
    temporary.replace(path)


def append_case(
    path: Path,
    episode: Episode,
    score: ScoreRecord,
) -> None:
    """Append one finished case to an existing partial file.

    Raises:
        FileNotFoundError: If the file does not exist. It is never created here,
            since a partial file without its header could not be resumed.
    """
    _append_line(path, _CaseLine(episode=episode, score=score).model_dump_json())


def append_server_error(
    path: Path,
    attempt: ServerErrorAttempt,
) -> None:
    """Append one attempt the model server failed to an existing partial file.

    Raises:
        FileNotFoundError: If the file does not exist, as for append_case.
    """
    _append_line(path, _ServerErrorLine(server_error=attempt).model_dump_json())


def read_partial(path: Path) -> Partial:
    """Read a partial file without changing it.

    Only whole lines are read: an append a crash cut short, even in the middle
    of a character, is left out. A cut finished case runs again; a cut server
    error is not counted. Lines are split on newline bytes only, since model
    text may hold other line-break characters.

    Args:
        path: The partial file.

    Returns:
        Its conditions, start time, finished cases and server errors in file
        order, and the size of its whole lines.

    Raises:
        ValueError: If the file has no header line, or a later line is neither
            a finished case nor a server error.
    """
    raw = path.read_bytes()
    whole = raw[: raw.rfind(b"\n") + 1]
    if len(whole) < len(raw):
        logger.warning(f"{path}: leaving out a last line that a crash cut short")
    lines = whole.decode("utf-8").split("\n")[:-1]
    if not lines:
        raise ValueError(f"{path} has no header line; it holds no finished cases, so delete it")
    header = _HeaderLine.model_validate_json(lines[0])
    later = [_LATER_LINE.validate_json(line) for line in lines[1:]]
    return Partial(
        conditions=header.conditions,
        started_at=header.started_at,
        cases=[(line.episode, line.score) for line in later if isinstance(line, _CaseLine)],
        server_errors=[line.server_error for line in later if isinstance(line, _ServerErrorLine)],
        whole_lines_size=len(whole),
    )


def drop_cut_tail(
    path: Path,
    partial: Partial,
) -> None:
    """Cut off a last line a crash left unfinished, so new lines append after whole lines."""
    if path.stat().st_size > partial.whole_lines_size:
        os.truncate(path, partial.whole_lines_size)
