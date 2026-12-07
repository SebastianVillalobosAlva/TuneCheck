# ruff: noqa: E501
"""Character-grid drawing helpers for the ASCII diagrams in the HTML deck.

A Grid is a 2D array of (character, css class). Boxes, arrows and text are placed by
column and row, so every diagram lines up in a monospace font. `render` turns the grid
into HTML with one <span> per run of cells that share a class.
"""

import html
import logging

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

_LIGHT = {"tl": "┌", "tr": "┐", "bl": "└", "br": "┘", "h": "─", "v": "│"}
_HEAVY = {"tl": "╔", "tr": "╗", "bl": "╚", "br": "╝", "h": "═", "v": "║"}
_ROUND = {"tl": "╭", "tr": "╮", "bl": "╰", "br": "╯", "h": "─", "v": "│"}
_PLAIN = {"tl": "+", "tr": "+", "bl": "+", "br": "+", "h": "-", "v": "|"}
_STYLES = {"light": _LIGHT, "heavy": _HEAVY, "round": _ROUND, "ascii": _PLAIN}
_HEADS = {(1, 0): "▶", (-1, 0): "◀", (0, 1): "▼", (0, -1): "▲"}


class Grid:
    """A character canvas that renders to colored HTML."""

    def __init__(
        self,
        width: int,
        height: int,
    ) -> None:
        self.width = width
        self.height = height
        self.cells: list[list[tuple[str, str]]] = [[(" ", "")] * width for _ in range(height)]

    def put(
        self,
        x: int,
        y: int,
        text: str,
        cls: str = "",
    ) -> None:
        """Write text left to right starting at column x, row y."""
        for i, ch in enumerate(text):
            if 0 <= x + i < self.width and 0 <= y < self.height:
                self.cells[y][x + i] = (ch, cls)

    def blit(
        self,
        other: "Grid",
        x: int,
        y: int,
    ) -> None:
        """Copy the non-blank cells of another grid onto this one at (x, y)."""
        for r, row in enumerate(other.cells):
            for c, (ch, cls) in enumerate(row):
                if ch != " " and 0 <= x + c < self.width and 0 <= y + r < self.height:
                    self.cells[y + r][x + c] = (ch, cls)

    def box(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        lines: list[str],
        cls: str,
        style: str = "light",
        title: str = "",
        text_cls: str = "",
        align: str = "center",
        tag: str = "",
    ) -> None:
        """Draw a box with border class `cls` and text lines inside.

        `title` sits in the top border, `tag` in the top-right corner (for a person marker).
        A line starting with `~` uses the muted class; `*` uses the border class, bold.
        """
        s = _STYLES[style]
        self.put(x, y, s["tl"] + s["h"] * (w - 2) + s["tr"], cls)
        self.put(x, y + h - 1, s["bl"] + s["h"] * (w - 2) + s["br"], cls)
        for r in range(1, h - 1):
            self.put(x, y + r, s["v"], cls)
            self.put(x + w - 1, y + r, s["v"], cls)
            self.put(x + 1, y + r, " " * (w - 2), "")
        if title:
            self.put(x + 2, y, f" {title} ", cls + " b")
        if tag:
            self.put(x + w - len(tag) - 3, y, f" {tag} ", "amber b")
        top = y + 1 + max(0, (h - 2 - len(lines)) // 2)
        for i, raw in enumerate(lines):
            c = text_cls or "ink"
            if raw.startswith("~"):
                raw, c = raw[1:], "mut"
            elif raw.startswith("*"):
                raw, c = raw[1:], cls + " b"
            if align == "center":
                tx = x + (w - len(raw)) // 2
            else:
                tx = x + 2
            self.put(tx, top + i, raw[: w - 2], c)

    def route(
        self,
        pts: list[tuple[int, int]],
        cls: str,
        head: bool = True,
        dashed: bool = False,
    ) -> None:
        """Draw a line through the points (axis-aligned), with an arrowhead at the end."""
        h, v = ("┄", "┆") if dashed else ("─", "│")
        for a, b in zip(pts, pts[1:], strict=False):
            (x1, y1), (x2, y2) = a, b
            if y1 == y2:
                for x in range(min(x1, x2), max(x1, x2) + 1):
                    self.put(x, y1, h, cls)
            else:
                for y in range(min(y1, y2), max(y1, y2) + 1):
                    self.put(x1, y, v, cls)
        for i in range(1, len(pts) - 1):
            px, py = pts[i - 1]
            x, y = pts[i]
            nx, ny = pts[i + 1]
            d_in = ((x > px) - (x < px), (y > py) - (y < py))
            d_out = ((nx > x) - (nx < x), (ny > y) - (ny < y))
            corner = {
                ((1, 0), (0, 1)): "┐",
                ((1, 0), (0, -1)): "┘",
                ((-1, 0), (0, 1)): "┌",
                ((-1, 0), (0, -1)): "└",
                ((0, 1), (1, 0)): "└",
                ((0, 1), (-1, 0)): "┘",
                ((0, -1), (1, 0)): "┌",
                ((0, -1), (-1, 0)): "┐",
            }.get((d_in, d_out))
            if corner:
                self.put(x, y, corner, cls)
        if head and len(pts) >= 2:
            (px, py), (x, y) = pts[-2], pts[-1]
            d = ((x > px) - (x < px), (y > py) - (y < py))
            self.put(x, y, _HEADS[d], cls)

    def render(self) -> str:
        """Return the grid as HTML text (to be placed inside a <pre>)."""
        out: list[str] = []
        for row in self.cells:
            parts: list[str] = []
            run, cur = "", None
            for ch, cls in row + [(" ", "\0")]:
                if cls != cur:
                    if run:
                        esc = html.escape(run, quote=False)
                        parts.append(f'<span class="{cur}">{esc}</span>' if cur else esc)
                    run, cur = "", cls
                run += ch
            out.append("".join(parts).rstrip())
        return "\n".join(out)


def bar(
    value: float,
    max_value: float,
    width: int,
) -> str:
    """Return a bar of block characters, `width` cells at max_value, eighths resolved."""
    eighths = round(width * 8 * value / max_value)
    full, rest = divmod(eighths, 8)
    partial = " ▏▎▍▌▋▊▉"[rest].strip()
    return "█" * full + partial


_FONT = {
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    "%": "11001 11010 00010 00100 01000 01011 10011",
    "/": "00001 00010 00010 00100 01000 01000 10000",
    "$": "01110 10101 10100 01110 00101 10101 01110",
    "k": "10000 10000 10010 10100 11000 10100 10010",
    "=": "00000 11111 00000 11111 00000 00000 00000",
    "v": "10001 10001 10001 10001 10001 01010 00100",
    "s": "01111 10000 10000 01110 00001 00001 11110",
    " ": "00000 00000 00000 00000 00000 00000 00000",
}


def bigtext(
    text: str,
    cls: str,
    px: int = 2,
) -> Grid:
    """Render text in a 5x7 block font, with a shaded drop shadow, as a Grid."""
    gw = 5 * px + 2
    g = Grid(len(text) * gw + 2, 8)
    for i, ch in enumerate(text):
        rows = _FONT[ch].split()
        for r, row in enumerate(rows):
            for c, bit in enumerate(row):
                if bit == "1":
                    g.put(i * gw + c * px + 1, r + 1, "▒" * px, "shade")
    for i, ch in enumerate(text):
        rows = _FONT[ch].split()
        for r, row in enumerate(rows):
            for c, bit in enumerate(row):
                if bit == "1":
                    g.put(i * gw + c * px, r, "█" * px, cls)
    return g


def pbar(
    g: Grid,
    x: int,
    y: int,
    n: float,
    total: float,
    width: int,
    cls: str,
) -> None:
    """Draw a shaded progress bar: filled blocks in `cls`, the rest as light shade."""
    k = round(width * n / total)
    g.put(x, y, "█" * k, cls)
    g.put(x + k, y, "░" * (width - k), "shade")


def pre_html(
    g: Grid,
    size: int = 16,
    style: str = "",
) -> str:
    """Wrap a rendered grid in a <pre> that fades in."""
    return f'<pre class="g rv" style="font-size:{size}px;{style}">{g.render()}</pre>'
