"""Draw docs/img/architecture.svg from docs/img/architecture.yaml.

The YAML file says what each part of TuneCheck is, who owns it, and what is
built, in review, or missing. This script only lays it out, so nobody edits the
drawing by hand and the two cannot disagree.

Run it after editing the YAML:
    uv run python docs/img/render_architecture.py

Check that the committed SVG is current (CI runs this through a test):
    uv run python docs/img/render_architecture.py --check
"""

import argparse
import logging
import sys
import textwrap
from html import escape
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
DATA = HERE / "architecture.yaml"
OUTPUT = HERE / "architecture.svg"

STATUSES = ("built", "simulated", "pr", "missing")
WIDTH = 1600
MARGIN = 30
GAP = 14
FONT = "Helvetica, Arial, sans-serif"
CHAR = 6.5  # Average width of a 13px character, a little generous so text never overflows.
LINE = 17
INK = "#1f2328"
MUTED = "#57606a"
OWNER = "#534AB7"
UNOWNED = "#B42318"
ITEM_COLORS = {"built": "#1A7F37", "simulated": "#BF8700", "pr": "#0969DA", "missing": "#8C959F"}
BOX_STYLES = {
    "Built": ("#EEF7EE", "#1A7F37", ""),
    "Partly built": ("#FFF8E6", "#BF8700", ""),
    "In review": ("#EEF4FC", "#0969DA", ""),
    "Not built": ("#FFFFFF", "#8C959F", "5 4"),
}


def _fail(message: str) -> None:
    """Stop with a message that names what to fix in the YAML."""
    raise ValueError(f"{DATA.name}: {message}")


def _wrap(text: str, width_px: float) -> list[str]:
    """Split text into lines that fit width_px at the 13px font."""
    return textwrap.wrap(text, max(10, int(width_px / CHAR))) or [""]


def _text(x: float, y: float, content: str, size: int = 13, **attrs: str) -> str:
    """One SVG text element. y is the baseline."""
    extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-family="{FONT}"'
        f"{extra}>{escape(content)}</text>"
    )


def _check_item(where: str, item: Any) -> None:
    """Refuse an item the drawing would get wrong."""
    if not isinstance(item, dict) or set(item) - {"status", "text", "pr"}:
        _fail(f"{where}: an item has only status, text, and pr")
    if item.get("status") not in STATUSES:
        _fail(f"{where}: status must be one of {list(STATUSES)}, got {item.get('status')!r}")
    if not isinstance(item.get("text"), str) or not item["text"].strip():
        _fail(f"{where}: an item needs text")
    if (item["status"] == "pr") != (type(item.get("pr")) is int):
        _fail(f"{where}: give a pr number exactly when the status is pr")


def _check(data: dict[str, Any]) -> None:
    """Refuse a YAML file with a missing group, a bad status, or a box with no items."""
    for key in ("title", "as_of", "flow", "rows", "groups"):
        if key not in data:
            _fail(f"missing top-level key {key!r}")
    placed = [name for row in data["rows"] for name in row]
    if sorted(placed) != sorted(data["groups"]):
        groups = list(data["groups"])
        _fail(f"rows must place every group exactly once: rows {placed}, groups {groups}")
    for row in data["flow"]["rows"]:
        for step in row:
            if step.get("status") not in STATUSES:
                _fail(f"flow state {step.get('state')!r} has status {step.get('status')!r}")
    for name, group in data["groups"].items():
        if not group.get("boxes"):
            _fail(f"group {name} has no boxes")
        if not isinstance(group.get("columns"), int) or group["columns"] < 1:
            _fail(f"group {name} needs columns, a number of 1 or more")
        for box in group["boxes"]:
            where = f"{name} / {box.get('title')}"
            if not box.get("items"):
                _fail(f"{where}: a box needs at least one item")
            if "owner" not in box and "owner" not in group:
                _fail(f"{where}: give an owner (null if nobody owns it yet)")
            for item in box["items"]:
                _check_item(where, item)


def box_status(items: list[dict[str, Any]]) -> str:
    """A box's status, from its items.

    "In review" only when every item not built on main is in a pull request, so a
    box with work still missing never reads as nearly done. A box with nothing on
    main is "Not built", even if some of it is in review; _in_review_note says how much.
    """
    statuses = {item["status"] for item in items}
    if statuses == {"built"}:
        return "Built"
    if "pr" in statuses and statuses <= {"built", "pr"}:
        return "In review"
    if statuses <= {"pr", "missing"}:
        return "Not built"
    return "Partly built"


def _in_review_note(items: list[dict[str, Any]]) -> str | None:
    """ "1 of 3 in review" for a box whose status hides the items in review, else None."""
    in_review = sum(item["status"] == "pr" for item in items)
    if not in_review or box_status(items) == "In review":
        return None
    return f"{in_review} of {len(items)} in review"


def _icon(status: str, x: float, y: float, pr: int | str | None) -> tuple[str, float]:
    """The marker before an item, centred on y, and the width it takes."""
    color = ITEM_COLORS[status]
    if status == "built":
        return (
            f'<circle cx="{x + 7}" cy="{y}" r="7" fill="{color}"/>'
            f'<path d="M{x + 3.5} {y}l2.5 2.6l4.6-5" fill="none" stroke="#fff" '
            'stroke-width="1.8"/>',
            20,
        )
    if status == "simulated":
        return (
            f'<circle cx="{x + 7}" cy="{y}" r="7" fill="{color}"/>'
            + _text(x + 7, y + 4, "S", 10, fill="#fff", text_anchor="middle", font_weight="bold"),
            20,
        )
    if status == "pr":
        label = f"#{pr}"
        width = 10 + 7 * len(label)
        return (
            f'<rect x="{x}" y="{y - 8}" width="{width}" height="16" rx="8" fill="{color}"/>'
            + _text(
                x + width / 2,
                y + 4,
                label,
                11,
                fill="#fff",
                text_anchor="middle",
                font_weight="bold",
            ),
            width + 6,
        )
    return (
        f'<circle cx="{x + 7}" cy="{y}" r="6" fill="none" stroke="{color}" stroke-width="1.3"/>',
        20,
    )


def _box(
    box: dict[str, Any], owner: str | None, x: float, y: float, width: float
) -> tuple[list[str], float]:
    """Draw one box at (x, y). Returns its parts and its height."""
    status = box_status(box["items"])
    top, parts = y, []
    for i, line in enumerate(textwrap.wrap(box["title"], max(10, int((width - 24) / 8.4)))):
        parts.append(_text(x + 12, y + 22 + i * 19, line, 15, fill=INK, font_weight="bold"))
    y += 19 * i
    owner_text = f"Owner: {owner}" if owner else "Owner: not assigned"
    parts.append(
        _text(x + 12, y + 40, owner_text, 12, fill=OWNER if owner else UNOWNED, font_weight="bold")
    )
    parts.append(
        _text(
            x + width - 10,
            y + 40,
            status,
            11,
            fill=BOX_STYLES[status][1],
            text_anchor="end",
            font_weight="bold",
        )
    )
    cursor = y + 50
    note = _in_review_note(box["items"])
    if note:
        parts.append(
            _text(
                x + width - 10,
                y + 55,
                note,
                11,
                fill=ITEM_COLORS["pr"],
                text_anchor="end",
                font_weight="bold",
            )
        )
        cursor += 14
    for item in box["items"]:
        marker, indent = _icon(item["status"], x + 12, cursor + 9, item.get("pr"))
        lines = _wrap(item["text"], width - 24 - indent)
        parts.append(marker)
        color = MUTED if item["status"] == "missing" else INK
        for i, line in enumerate(lines):
            parts.append(_text(x + 12 + indent, cursor + 13 + i * LINE, line, 13, fill=color))
        cursor += len(lines) * LINE + 6
    return parts, cursor - top + 8


def _group_layout(group: dict[str, Any], x: float, width: float) -> tuple[list[tuple], float]:
    """Place a group's boxes in a grid, each row as tall as its tallest box.

    Returns (box, owner, x, y offset, width, height) for each box, and the group's height.
    """
    columns = group["columns"]
    inner = width - 2 * GAP
    box_width = (inner - (columns - 1) * GAP) / columns
    placed, top = [], 58.0
    boxes = group["boxes"]
    for start in range(0, len(boxes), columns):
        row = [
            (box, box.get("owner", group.get("owner"))) for box in boxes[start : start + columns]
        ]
        tallest = max(_box(box, owner, 0, 0, box_width)[1] for box, owner in row)
        for i, (box, owner) in enumerate(row):
            placed.append((box, owner, x + GAP + i * (box_width + GAP), top, box_width, tallest))
        top += tallest + GAP
    return placed, top


def _flow(flow: dict[str, Any], y: float) -> tuple[list[str], float]:
    """The state machine band: each state as a pill coloured by its status."""
    parts = [_text(MARGIN, y + 16, flow["label"], 16, fill=INK, font_weight="bold")]
    top = y + 30
    for row in flow["rows"]:
        x = MARGIN
        for i, step in enumerate(row):
            width = 18 + 7.6 * len(step["state"])
            color = ITEM_COLORS[step["status"]]
            parts.append(
                f'<rect x="{x:.1f}" y="{top:.1f}" width="{width:.1f}" height="26" rx="13" '
                f'fill="#fff" stroke="{color}" stroke-width="1.5"/>'
            )
            parts.append(
                _text(
                    x + width / 2,
                    top + 17,
                    step["state"],
                    12,
                    fill=color,
                    text_anchor="middle",
                    font_weight="bold",
                )
            )
            x += width
            if i < len(row) - 1:
                parts.append(_text(x + 11, top + 18, "→", 14, fill=MUTED, text_anchor="middle"))
                x += 22
        top += 34
    for i, line in enumerate(_wrap(flow["note"], WIDTH - 2 * MARGIN)):
        parts.append(_text(MARGIN, top + 12 + i * LINE, line, 13, fill=MUTED))
        top += LINE
    return parts, top + 10


def _legend(y: float) -> list[str]:
    """What each marker and box style means."""
    parts, x = [], MARGIN
    for status, label in [
        ("built", "Built on main"),
        ("simulated", "On main, but a stub, fake, or skeleton"),
        ("pr", "Open pull request, not merged"),
        ("missing", "Not built"),
    ]:
        marker, indent = _icon(status, x, y, "N" if status == "pr" else None)
        parts += [marker, _text(x + indent, y + 4, label, 13, fill=INK)]
        x += indent + CHAR * len(label) + 26
    parts.append(_text(x, y + 4, "Owner: name", 13, fill=OWNER, font_weight="bold"))
    x += 110
    parts.append(_text(x, y + 4, "Owner: not assigned", 13, fill=UNOWNED, font_weight="bold"))
    x += 170
    for label, (fill, stroke, dash) in BOX_STYLES.items():
        parts.append(
            f'<rect x="{x}" y="{y - 8}" width="26" height="16" rx="3" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.2" stroke-dasharray="{dash}"/>'
        )
        parts.append(_text(x + 32, y + 4, label, 13, fill=INK))
        x += 50 + CHAR * len(label)
    return parts


def render(data: dict[str, Any]) -> str:
    """The whole SVG for one YAML document."""
    _check(data)
    parts = [_text(MARGIN, 40, data["title"], 26, fill=INK, font_weight="bold")]
    y = 64.0
    for line in _wrap(data["as_of"], WIDTH - 2 * MARGIN):
        parts.append(_text(MARGIN, y, line, 14, fill=MUTED))
        y += 19
    parts += _legend(y + 12)
    flow_parts, y = _flow(data["flow"], y + 36)
    parts += flow_parts
    for row in data["rows"]:
        total = sum(data["groups"][name]["columns"] for name in row)
        x, layouts = float(MARGIN), []
        for name in row:
            group = data["groups"][name]
            width = (WIDTH - 2 * MARGIN - (len(row) - 1) * GAP) * group["columns"] / total
            placed, height = _group_layout(group, x, width)
            layouts.append((group, x, width, placed, height))
            x += width + GAP
        row_height = max(layout[4] for layout in layouts)
        for group, gx, width, placed, _ in layouts:
            parts.append(
                f'<rect x="{gx:.1f}" y="{y:.1f}" width="{width:.1f}" height="{row_height:.1f}" '
                f'rx="12" fill="#F6F8FA" stroke="#8C959F" stroke-width="1" stroke-dasharray="6 4"/>'
            )
            parts.append(_text(gx + GAP, y + 26, group["title"], 19, fill=INK, font_weight="bold"))
            subtitle = group["subtitle"]
            if group.get("owner"):
                subtitle = f"{subtitle} · owner: {group['owner']}"
            parts.append(_text(gx + GAP, y + 46, subtitle, 13, fill=MUTED))
            for box, owner, bx, top, bwidth, bheight in placed:
                fill, stroke, dash = BOX_STYLES[box_status(box["items"])]
                parts.append(
                    f'<rect x="{bx:.1f}" y="{y + top:.1f}" width="{bwidth:.1f}" '
                    f'height="{bheight:.1f}" rx="8" fill="{fill}" stroke="{stroke}" '
                    f'stroke-width="1.3" stroke-dasharray="{dash}"/>'
                )
                box_parts, _ = _box(box, owner, bx, y + top, bwidth)
                parts += box_parts
        y += row_height + GAP
    y += 6
    parts.append(
        _text(
            MARGIN,
            y + 8,
            "Drawn from docs/img/architecture.yaml by docs/img/render_architecture.py. "
            "Edit the YAML, not this file.",
            12,
            fill=MUTED,
        )
    )
    height = y + 24
    body = "\n".join(parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height:.0f}" '
        f'viewBox="0 0 {WIDTH} {height:.0f}" role="img">\n'
        f"<title>{escape(data['title'])}</title>\n"
        f'<rect width="100%" height="100%" fill="#FFFFFF"/>\n{body}\n</svg>\n'
    )


def main() -> None:
    """Write the SVG, or with --check, fail if the committed one is out of date."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the SVG is out of date")
    args = parser.parse_args()
    svg = render(yaml.safe_load(DATA.read_text(encoding="utf-8")))
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != svg:
            logger.error(
                f"{OUTPUT.name} is out of date: uv run python docs/img/render_architecture.py"
            )
            sys.exit(1)
        logger.info(f"{OUTPUT.name} is current")
        return
    OUTPUT.write_text(svg, encoding="utf-8")
    logger.info(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
