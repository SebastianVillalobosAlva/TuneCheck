"""Small ASCII sprites of Tunny the mascot (a tuna with a tuning-fork tail) for the dividers.

Each pose is a list of text lines, all drawn in a monospace font. Markup:
  the first TAIL columns of a line are the tuning-fork tail (coral),
  text between the marks ⟦ and ⟧ is a prop (amber),
  everything else is the body (teal).
"""

from html import escape

TAIL = 9


def _body(
    eye: str,
    mouth: str,
) -> list[str]:
    """Tunny facing right: tail with sound arcs on the left, tuna body on the right."""
    return [
        "                  ,-.         ",
        "  ,===.       _.-'  `-._      ",
        " ) |   '=====-'          `.   ",
        "(  |    =====(    " + eye + "    " + mouth + "  )  ",
        " ) |   ,=====-.          _.'  ",
        "  `===' .     `-._    _.-'    ",
        "                 `--'         ",
    ]


def _pose(
    eye: str,
    mouth: str,
    above: list[str] | None = None,
    below: list[str] | None = None,
    front: dict[int, str] | None = None,
) -> list[str]:
    """Compose the body with props above, below, or in front of the nose."""
    lines = list(above or []) + _body(eye, mouth)
    off = len(above or [])
    for row, text in (front or {}).items():
        lines[off + row] = lines[off + row].rstrip() + text
    return lines + list(below or [])


POSES: dict[str, list[str]] = {
    # sitting on top of the torus, relaxed, a tiny state arrow floating by
    "platform": _pose("-", "u", above=["                         ⟦z z⟧"]),
    # planting a flag on the loss surface
    "training": _pose("o", "u", above=["                  ⟦|>⟧", "                  ⟦|⟧"]),
    # peering at the sphere through a magnifying glass
    "audit": _pose("O", "o", front={2: "  ⟦.-.⟧", 3: " ⟦(   )=⟧", 4: "  ⟦`-'⟧"}),
    # pushing the cube, sweat drops flying
    "sandbox": _pose(">", "~", above=["   ⟦' . '⟧"], front={3: "⟦|⟧"}),
    # cheering on top of the bars
    "results": _pose("^", "u", above=["    ⟦*   +   *⟧"]),
}


def render(
    key: str,
    size: int = 18,
    style: str = "",
) -> str:
    """Return the sprite as a <pre> with colored spans."""
    out = []
    for line in POSES[key]:
        html, prop = "", False
        for i, ch in enumerate(line):
            if ch == "⟦":
                prop = True
                continue
            if ch == "⟧":
                prop = False
                continue
            cls = "amber" if prop else ("coral" if i < TAIL else "teal")
            html += f'<span class="{cls}">{escape(ch)}</span>' if ch != " " else " "
        out.append(html)
    return (
        f'<pre class="tun rv" style="font-size:{size}px;line-height:{size}px;font-weight:700;{style}">'
        + "\n".join(out)
        + "</pre>"
    )


if __name__ == "__main__":
    for k, v in POSES.items():
        print(k)
        print("\n".join(v).replace("⟦", "").replace("⟧", ""))
