"""The partial file: an arm's finished cases, written as they finish so a crash loses none.

Line 1 is a header: the conditions the arm runs under and when it started.
Every later line is one finished case, its episode and its score. Lines are
only ever appended, and a later line for a case replaces an earlier one (on
resume, a case whose episode ended in a model error runs again).
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from tunecheck.contracts import Episode, ScoreRecord

logger = logging.getLogger(__name__)


class _HeaderLine(BaseModel):
    """Line 1: how the arm runs, and when its first attempt started."""

    model_config = ConfigDict(extra="forbid")

    header: dict[str, Any]
    started_at: datetime


class _CaseLine(BaseModel):
    """Every later line: one finished case."""

    model_config = ConfigDict(extra="forbid")

    episode: Episode
    score: ScoreRecord


def start_partial(
    path: Path,
    header: dict[str, Any],
    started_at: datetime,
) -> None:
    """Create a partial file holding only its header line.

    Args:
        path: The file to create. It must not exist yet; its folder is created.
        header: The conditions the arm runs under, as JSON values.
        started_at: When the arm started.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(_HeaderLine(header=header, started_at=started_at).model_dump_json() + "\n")


def append_case(
    path: Path,
    episode: Episode,
    score: ScoreRecord,
) -> None:
    """Append one finished case to a partial file."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_CaseLine(episode=episode, score=score).model_dump_json() + "\n")


def read_partial(
    path: Path,
) -> tuple[dict[str, Any], datetime, list[tuple[Episode, ScoreRecord]]]:
    """Read a partial file, first dropping a last line that a crash cut short.

    Args:
        path: The partial file.

    Returns:
        The header, when the arm started, and every finished case in file order.

    Raises:
        ValueError: If the file has no header, or a line is not a finished case.
    """
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):  # The crash interrupted a write; that case runs again.
        text = text[: text.rfind("\n") + 1]
        path.write_text(text, encoding="utf-8")
        logger.warning(f"{path}: dropped a last line that was only partly written")
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"{path} has no header and no finished cases; delete it and run again")
    first = _HeaderLine.model_validate_json(lines[0])
    cases = [_CaseLine.model_validate_json(line) for line in lines[1:]]
    return first.header, first.started_at, [(line.episode, line.score) for line in cases]
