"""Tunny, the mascot: a hooded one-eyed entity with five arms, one per agent.

The head is typed by hand. The arms are generated: each is a wavy line that runs from the
shoulders to a tip glyph, so the five arms can be tuned by changing a few numbers.
"""

import logging
import math

from ascii import Grid

logger = logging.getLogger(__name__)

_SWAP = str.maketrans("▌▙▛▐▟▜", "▐▟▜▌▙▛")
# Left half (19 columns) and the centre cell of each head row; the right half is the mirror.
_HALF = [
    ("             ▄▄▄▄▄▄", "█"),
    ("         ▄▄██▀▀▀░░░░", "░"),
    ("       ▄██▀░░▒▒▒▓▓▓▓", "▓"),
    ("      ██▀ ░▒▓▓▓▀▀▀▀▀", "▀"),
    ("     ██  ░▒▓▓▀", " "),
    ("     ██  ░▒▓▌", "◉"),
    ("     ██  ░▒▓▓▄", " "),
    ("      ██▄ ░▒▓▓▓▄▄▄▄▄", "▄"),
    ("       ▀██▄░░▒▒▒▓▓▓▓", "▓"),
    ("         ▀▀██▄▄▄░░░░", "░"),
    ("            ▀▀▀▀▀██▄", "▄"),
]


def _head() -> list[str]:
    """Build the head rows by mirroring each left half."""
    rows = []
    for left, mid in _HALF:
        left = left.ljust(19)
        rows.append(left + mid + left[::-1].translate(_SWAP))
    return rows


HEAD = _head()

# (name, tip glyph, css class, end column, wave phase)
ARMS = [
    ("DATA", "◆", "teal", 4, 0.0),
    ("TRAIN", "▲", "violet", 14, 1.2),
    ("ORCH", "●", "blue", 24, 2.4),
    ("BUILD", "■", "orchid", 34, 3.6),
    ("AUDIT", "◉", "amber", 44, 4.8),
]
WIDTH = 49
ARM_ROWS = 10


def _arm_columns(
    start: int,
    end: int,
    phase: float,
) -> list[int]:
    """Column of the arm on each row: a smooth move from start to end plus a wobble."""
    cols = []
    for r in range(ARM_ROWS):
        t = r / (ARM_ROWS - 1)
        ease = t**1.6
        wobble = 0.9 * math.sin(phase + r * 0.95) * math.sin(math.pi * t)
        cols.append(round(start + (end - start) * ease + wobble))
    return cols


def _draw_arm(
    g: Grid,
    top: int,
    cols: list[int],
    cls: str,
    tip: str,
) -> None:
    """Draw one arm as box-drawing curves, with a tip glyph on the last row."""
    for r in range(len(cols) - 1):
        x0, x1 = cols[r], cols[r + 1]
        y = top + r
        if x0 == x1:
            g.put(x0, y, "│", cls)
        elif x1 > x0:
            g.put(x0, y, "╰" + "─" * (x1 - x0 - 1) + "╮", cls)
        else:
            g.put(x1, y, "╭" + "─" * (x0 - x1 - 1) + "╯", cls)
    g.put(cols[-1], top + len(cols) - 1, tip, cls + " tip")


def tunny_html() -> str:
    """Return Tunny as HTML for a <pre> (head, five arms, a label under each arm)."""
    g = Grid(WIDTH, len(HEAD) + ARM_ROWS + 5)
    left = (WIDTH - len(HEAD[0])) // 2
    for dx in (9, 19, 29):
        g.put(left + dx, 0, "╻", "hood")
        g.put(left + dx, 1, "┃", "hood")
    for i, line in enumerate(HEAD):
        g.put(left, i + 2, line, "hood")
    for i in (4, 5, 6):
        g.put(left + 14, i + 2, "▒" * 11, "void")
    g.put(left + 15, 6, " ▄▄▄███▄▄▄ ", "eye")
    g.put(left + 15, 7, "▐█████████▌", "eye")
    g.put(left + 15, 8, " ▀▀▀███▀▀▀ ", "eye")
    g.put(left + 20, 7, "◉", "pupil")
    top = len(HEAD) + 2
    starts = [21, 22, 24, 26, 27]
    for (name, tip, cls, end, ph), st in zip(ARMS, starts):
        _draw_arm(g, top, _arm_columns(st, end, ph), cls, tip)
        g.put(max(0, end - len(name) // 2), top + ARM_ROWS + 1, name, cls + " b")
    text = g.render()
    return text
