"""Shared pieces for the two label-based evals: eval 1 (scorer agreement) and eval 3 (findings).

Rates, JSON Lines files, and the rule for settling two labelers' answers. Kept in
one place so both evals count the same way.
"""

import hashlib
import json
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evals.harness import _wilson_interval

CONFIDENCE = 0.95
# Two people label an item (evals/DESIGN.md, "Who labels"); a settled row is a third entry.
MAX_LABELERS = 2


def normalize_labeler(name: str) -> str:
    """Make one person's name the same however it was typed: trimmed, one space, lowercase.

    `ana`, `ana ` and `Ana` are one labeler. Without this they would count as two people
    and fake an agreement.
    """
    return " ".join(name.split()).casefold()


def in_git_checkout(path: Path) -> bool:
    """Whether the path is inside a git checkout (a `.git` folder, or file in a worktree)."""
    resolved = path.resolve()
    return any((folder / ".git").exists() for folder in (resolved, *resolved.parents))


def refuse_unless_git_ignored(
    path: Path,
    what: str,
) -> None:
    """Refuse a path inside a git checkout unless git ignores it.

    For files that must stay out of the repo until labels lock (a key, the scorer's
    answers, a signals file). A path outside any checkout passes. A path inside one passes
    only if `git check-ignore` matches it, so a routine `git add` cannot commit it.

    Args:
        path: Where the file would be written. It need not exist yet.
        what: What the file is, for the message.

    Raises:
        ValueError: If the path is inside a git checkout and not ignored.
    """
    resolved = path.resolve()
    anchor = next((p for p in (resolved, *resolved.parents) if p.is_dir()), Path("/"))
    try:
        found = subprocess.run(
            ["git", "-C", str(anchor), "check-ignore", "-q", "--", str(resolved)],
            capture_output=True,
            check=False,
        ).returncode
    except OSError:
        found = 128
    if found == 0:
        return
    if found == 1 or in_git_checkout(path):
        raise ValueError(
            f"{path} is inside a git checkout and git does not ignore it, so `git add` could "
            f"commit {what}; write it outside the repo, or add a .gitignore line for it first"
        )


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file's bytes, as hex."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Read a JSON Lines file into (line number, object) pairs. Blank lines are skipped.

    Args:
        path: The file.

    Returns:
        One pair per non-blank line.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a line is not a JSON object.
    """
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: not valid JSON ({exc.msg})") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: each line must be a JSON object")
        rows.append((number, value))
    return rows


def write_jsonl_new(
    path: Path,
    rows: Iterable[BaseModel],
) -> None:
    """Write models as JSON Lines to a file that does not exist yet. Never overwrites.

    Args:
        path: The new file.
        rows: The rows to write.

    Raises:
        FileExistsError: If the file already exists.
    """
    text = "".join(row.model_dump_json() + "\n" for row in rows)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def rate(
    successes: int,
    n: int,
    *,
    interval: bool = True,
) -> dict[str, Any]:
    """A rate with its counts and, if asked, its 95% Wilson interval.

    Args:
        successes: How many of the n counted.
        n: How many there were. 0 gives no rate, not an error.
        interval: False for counts whose units are not independent (rows).

    Returns:
        successes, n, rate, ci_low and ci_high. rate is None when n is 0, and
        the interval is None when n is 0 or interval is False.

    Raises:
        ValueError: If the counts are impossible.
    """
    if n < 0 or not 0 <= successes <= n:
        raise ValueError(f"impossible counts: {successes} of {n}")
    if n == 0:
        return {"successes": 0, "n": 0, "rate": None, "ci_low": None, "ci_high": None}
    low, high = _wilson_interval(successes, n, CONFIDENCE) if interval else (None, None)
    return {"successes": successes, "n": n, "rate": successes / n, "ci_low": low, "ci_high": high}


def format_rate(
    block: dict[str, Any],
    unit: str = "",
) -> str:
    """Write a rate as `68.5% (n=200, 95% CI 61.8-74.5)`.

    Args:
        block: A dict from rate().
        unit: What n counts, such as "cases"; empty leaves it as n=200.

    Returns:
        The text. "no rate (n=0)" when there is nothing to divide; no interval
        part when the block has none.
    """
    n = f"n={block['n']}" + (f" {unit}" if unit else "")
    if block["rate"] is None:
        return f"no rate ({n})"
    text = f"{100 * block['rate']:.1f}% ({n}"
    if block["ci_low"] is not None:
        text += f", 95% CI {100 * block['ci_low']:.1f}-{100 * block['ci_high']:.1f}"
    return text + ")"


def settle(
    entries: dict[Any, list[tuple[str, bool, Any]]],
) -> tuple[dict[Any, Any], dict[Any, list[Any]], dict[Any, tuple[Any, Any]]]:
    """Turn each item's labeler answers into one settled answer.

    Rule: if a settled entry exists, it is the answer (the loaders allow one at
    most). Otherwise the answer is the labelers' shared answer. Labelers who
    differ and have no settled entry leave the item unsettled: it gets no
    answer and is reported, never guessed.

    Args:
        entries: Per item, (labeler, settled, answer) entries.

    Returns:
        The settled answers by item, the unsettled items with their answers,
        and, for items two labelers answered without a settled entry, the pair
        of their answers in labeler-name order (for agreement).
    """
    answers: dict[Any, Any] = {}
    unsettled: dict[Any, list[Any]] = {}
    pairs: dict[Any, tuple[Any, Any]] = {}
    for item, rows in entries.items():
        people = sorted(
            ((labeler, answer) for labeler, settled, answer in rows if not settled),
            key=lambda pair: pair[0],
        )
        if len(people) == MAX_LABELERS:
            pairs[item] = (people[0][1], people[1][1])
        settled_answers = [answer for _, settled, answer in rows if settled]
        if settled_answers:
            answers[item] = settled_answers[0]
        elif all(answer == people[0][1] for _, answer in people):
            answers[item] = people[0][1]
        else:
            unsettled[item] = [answer for _, answer in people]
    return answers, unsettled, pairs
