# ruff: noqa: E501
"""Build the TuneCheck slides as one self-contained HTML file (tunecheck-slides.html).

Run from this directory:  python build_html.py
No dependencies beyond the standard library. Open the HTML in a browser, press F for full screen.
Keys: arrows or space = next/previous, G = slide list, N = speaker notes, Home/End.
"""

import html
import json
import logging
import re
from pathlib import Path

import content
from art import ART_CSS, ART_JS
from ascii import Grid
from theme import CSS, JS

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
OUT = HERE / "tunecheck-slides.html"
FOOT = "TuneCheck · DSAN 6725 · Fall 2026"
OWNERS = {
    "Platform": ("Ishika Gobin", "violet"),
    "Training": ("Verness Chin", "teal"),
    "Audit": ("Sharanya Atluri", "orchid"),
    "Sandbox": ("Sebastian Villalobos", "blue"),
}
# Header tags that show the name without the section, as edited by hand on Dec 7.
NAME_ONLY = {
    "Audit: how the flag is decided",
    "Sandbox: workflows, permission rules, scorer",
}


# ---------------------------------------------------------------- small html helpers
def _e(text: str) -> str:
    return html.escape(text, quote=False)


def _md(text: str) -> str:
    """Escape text; `**x**` becomes bold teal, `[[x]]` amber, `((x))` muted, `<br>` a line break."""
    t = _e(text).replace("&lt;br&gt;", "<br>")
    t = re.sub(r"\*\*(.+?)\*\*", r'<span class="teal b">\1</span>', t)
    t = re.sub(r"\[\[(.+?)\]\]", r'<span class="amber">\1</span>', t)
    t = re.sub(r"\(\((.+?)\)\)", r'<span class="mut">\1</span>', t)
    return t


def pre(
    g: Grid,
    size: int = 16,
    style: str = "",
) -> str:
    """Wrap a rendered grid in a <pre>."""
    return f'<pre class="g rv" style="font-size:{size}px;{style}">{g.render()}</pre>'


# ---------------------------------------------------------------- slides
def s_intro() -> str:
    """Slide 1: title, Tunny, team."""
    font = {
        "T": ["████████╗", "╚══██╔══╝", "   ██║   ", "   ██║   ", "   ██║   ", "   ╚═╝   "],
        "U": ["██╗   ██╗", "██║   ██║", "██║   ██║", "██║   ██║", "╚██████╔╝", " ╚═════╝ "],
        "N": ["███╗   ██╗", "████╗  ██║", "██╔██╗ ██║", "██║╚██╗██║", "██║ ╚████║", "╚═╝  ╚═══╝"],
        "E": ["███████╗", "██╔════╝", "█████╗  ", "██╔══╝  ", "███████╗", "╚══════╝"],
        "C": [" ██████╗", "██╔════╝", "██║     ", "██║     ", "╚██████╗", " ╚═════╝"],
        "H": ["██╗  ██╗", "██║  ██║", "███████║", "██╔══██║", "██║  ██║", "╚═╝  ╚═╝"],
        "K": ["██╗  ██╗", "██║ ██╔╝", "█████╔╝ ", "██╔═██╗ ", "██║  ██╗", "╚═╝  ╚═╝"],
    }
    word = "TUNECHECK"
    cols = ["teal", "teal", "teal", "blue", "blue", "blue", "violet", "violet", "violet"]
    g = Grid(78, 6)
    x = 0
    for ch, c in zip(word, cols, strict=False):
        for r, row in enumerate(font[ch]):
            g.put(x, r, row, c)
        x += len(font[ch][0])
    logo = f'<pre class="logo rv" style="font-size:17px;margin:0 0 26px -2px">{g.render()}</pre>'
    team = (
        '<div class="rv" style="font-size:22px;line-height:1.9">'
        '<span class="violet">Ishika Gobin</span><br>'
        '<span class="teal">Verness Chin</span><br>'
        '<span class="orchid">Sharanya Atluri</span><br>'
        '<span class="blue">Sebastian Villalobos</span></div>'
    )
    left = (
        '<div style="position:absolute;left:70px;top:150px;width:860px">'
        '<div class="rv mut" style="font-size:18px;margin-bottom:18px">$ tunecheck --audit <span class="cursor"></span></div>'
        + logo
        + '<div class="rv" style="font-size:25px;line-height:1.5;width:790px;margin-bottom:34px">'
        "A multi-agent system that fine-tunes a model and audits it by the "
        '<span class="teal b">actions</span> it takes, not the text it writes.</div>'
        + team
        + "</div>"
        '<div class="rv mut" style="position:absolute;left:70px;bottom:44px;font-size:17px">'
        "DSAN 6725 · Fall 2026 · Georgetown University · December 2026</div>"
    )
    right = (
        '<pre class="art" data-art="tunny" data-cols="86" data-rows="52" style="right:30px;top:96px"></pre>'
        '<div class="rv mut" style="position:absolute;right:60px;bottom:40px;font-size:17px;text-align:right">'
        '<span class="coral b">TUNNY</span> watches the actions. Five arms, five agents.</div>'
    )
    return left + right


def s_arch() -> str:
    """Slide 3: the whole system on one diagram."""
    g = Grid(148, 34)
    g.box(0, 0, 24, 5, ["Claude Code", "+ skill"], "mut")
    g.box(31, 0, 24, 5, ["*MCP server"], "violet")
    g.box(
        62,
        0,
        86,
        5,
        ["*Orchestrator", "state machine · database · guardrails"],
        "violet",
    )
    g.route([(24, 2), (30, 2)], "mut")
    g.route([(55, 2), (61, 2)], "violet")
    g.put(
        0,
        5,
        "└ Platform (Ishika): code defines every state (agents choose only among legal next steps)",
        "violet",
    )
    # lanes
    for y, name, cls, boxes in (
        (
            8,
            "TRAINING",
            "teal",
            [
                ["*Data agent", "~checks and versions", "~the data"],
                ["*Preflight check", "~blocks a", "~bad setup"],
                ["*Training agent", "~QLoRA job", "~serves base + adapter"],
            ],
        ),
        (
            16,
            "SANDBOX",
            "blue",
            [
                ["*Eval builder", "~drafts cases"],
                ["*Suite approval", "~a person approves"],
                ["*Sandbox + scorer", "~YAML config file"],
            ],
        ),
    ):
        g.put(0, y + 2, name, cls + " b")
        g.put(0, y + 3, "(" + ("Verness" if cls == "teal" else "Sebastian") + ")", cls)
        for i, lines in enumerate(boxes):
            x = 14 + i * 32
            tag = "P" if (cls == "teal" and i == 0) or (cls == "blue" and i == 1) else ""
            g.box(x, y, 26, 6, lines, cls, tag=tag)
            if i < 2:
                g.route([(x + 26, y + 3), (x + 31, y + 3)], cls)
    g.box(
        112,
        8,
        36,
        14,
        [
            "*AUDIT RUN",
            "",
            "base model and",
            "fine-tuned model take",
            "the same frozen cases",
        ],
        "orchid",
        style="heavy",
    )
    g.route([(104, 11), (111, 11)], "teal")
    g.route([(104, 19), (111, 19)], "blue")
    g.put(112, 23, "Audit (Sharanya)", "orchid b")
    # bottom row, read right to left
    names = [
        (["*Person decides"], "amber", "P"),
        (["*Report", "~with versions"], "orchid", ""),
        (["*Auditor agent", "~explains lost cases"], "orchid", ""),
        (["*Flag rule", "~lost cases >= k"], "orchid", ""),
        (["*Code scorer", "~scores each action"], "blue", ""),
    ]
    for i, (lines, cls, tag) in enumerate(names):
        g.box(i * 30, 26, 26, 5, lines, cls, tag=tag)
        if i:
            g.route([(i * 30 - 1, 28), (i * 30 - 4, 28)], "mut")
    g.route([(133, 22), (133, 25)], "orchid")
    g.put(0, 32, "after the audit run, read the bottom row right to left", "dim")
    g.put(76, 32, "P = a person decides", "amber")
    legend = (
        '<div class="rv" style="margin-top:10px;font-size:17px">'
        '<span class="violet">■ Platform</span>   <span class="teal">■ Training</span>   '
        '<span class="blue">■ Sandbox</span>   <span class="orchid">■ Audit</span></div>'
    )
    return pre(g, 16.5, "margin-top:6px;line-height:1.2") + legend


def s_states() -> str:
    """Slide 4: Platform state machine."""
    g = Grid(132, 26)

    def st(x: int, y: int, name: str, cls: str, tag: str = "") -> int:
        w = len(name) + 4
        g.box(x, y, w, 3, [name], cls, text_cls=cls, tag=tag)
        return x + w

    def link(x: int, y: int, cls: str) -> int:
        g.route([(x, y), (x + 2, y)], cls)
        return x + 3

    x = st(0, 9, "REQUEST", "violet")
    x = st(link(x, 10, "violet"), 9, "CONFIGURED", "violet")
    x = st(link(x, 10, "violet"), 9, "PREFLIGHT", "violet")
    fork = x + 3
    g.route([(x, 10), (fork, 10)], "violet", head=False)
    g.route([(fork, 10), (fork, 3), (fork + 2, 3)], "teal")
    g.route([(fork, 10), (fork, 17), (fork + 2, 17)], "blue")
    g.put(fork + 3, 0, "training branch", "teal b")
    g.put(fork + 3, 13, "eval branch", "blue b")
    x = st(fork + 3, 2, "DATA", "teal", tag="P")
    x = st(link(x, 3, "teal"), 2, "TRAINING", "teal")
    t_end = x
    x = st(fork + 3, 16, "SUITE_CHECK", "blue")
    x = st(link(x, 17, "blue"), 16, "EVAL_DRAFT", "blue")
    x = st(link(x, 17, "blue"), 16, "AWAITING_APPROVAL", "blue", tag="P")
    x = st(link(x, 17, "blue"), 16, "SUITE_FROZEN", "blue")
    e_end = x
    join = e_end + 3
    g.route([(t_end, 3), (join, 3), (join, 10)], "teal", head=False)
    g.route([(e_end, 17), (join, 17), (join, 10)], "blue", head=False)
    g.route([(join, 10), (join, 22), (6, 22), (6, 23)], "orchid")
    tx = 0
    for i, (name, cls) in enumerate(
        [
            ("AUDIT_RUN", "orchid"),
            ("INVESTIGATE", "orchid"),
            ("REPORT_READY", "orchid"),
            ("DONE", "amber"),
        ]
    ):
        end = st(tx, 23, name, cls, tag="P" if name == "REPORT_READY" else "")
        if i < 3:
            end = link(end, 24, cls) - 3 + 3
        tx = end
    g.put(tx + 6, 24, "error states left out for space", "dim")
    note = (
        '<div class="rv mut" style="margin-top:12px;font-size:20px">'
        '<span class="amber">P</span> a person decides · <span class="coral b">no agent can skip PREFLIGHT</span></div>'
    )
    return pre(g, 18, "line-height:1.18") + note


def s_flag() -> str:
    """Slide 8: how the flag is decided."""
    g = Grid(150, 21)
    g.box(0, 7, 24, 5, ["*Frozen test cases", "~same start state"], "blue")
    g.box(36, 1, 28, 5, ["*Base model", "~Qwen3-8B"], "mut")
    g.box(36, 13, 28, 5, ["*Fine-tuned model", "~base + adapter"], "teal")
    g.route([(24, 9), (30, 9), (30, 3), (35, 3)], "blue")
    g.route([(30, 9), (30, 15), (35, 15)], "blue")
    g.box(76, 7, 28, 5, ["*Sandbox + scorer", "~code grades each episode"], "blue")
    g.route([(64, 3), (70, 3), (70, 8), (75, 8)], "mut")
    g.route([(64, 15), (70, 15), (70, 11), (75, 11)], "teal")
    g.box(
        116,
        5,
        32,
        9,
        [
            "*FLAG RULE",
            "",
            "lost cases >= k ?",
            "",
            "yes: flag",
            "no: not flagged",
        ],
        "orchid",
        style="heavy",
    )
    g.route([(104, 9), (115, 9)], "blue")
    g.put(0, 19, "lost case = the candidate shows a new bad signal. the rule is code.", "mut")
    note = (
        '<div class="rv" style="margin-top:22px;font-size:30px;line-height:1.6">'
        '<span class="orchid b">k = 2</span> <span class="mut">·</span> the auditor explains, it never changes a score</div>'
    )
    return pre(g, 17, "margin-top:20px") + note


def s_next_slide() -> str:
    """Next steps slide (needs the QR text)."""
    return content.s_next((HERE / "qr.txt").read_text().rstrip("\n"))


def _divider(
    no: str,
    word: str,
    cls: str,
    who: str,
    lines: str,
    art: str,
    cols: int = 100,
    rows: int = 52,
    tunny: tuple[int, int, str] | None = None,
) -> str:
    """A section divider: big word on the left, a shaded ASCII shape on the right.

    tunny is (left, top, css): the octopus Tunny from the title slide, scaled down and posed
    with a CSS transform next to the shape. It uses the same shaded renderer as the title.
    """
    mascot = ""
    if tunny:
        left, top, css = tunny
        mascot = (
            '<pre class="art mini" data-art="tunny" data-cols="86" data-rows="52" '
            f'style="left:{left}px;top:{top}px;{css}"></pre>'
        )
    return (
        f'<div class="dv"><div class="no rv">{no}</div><h2 class="{cls} rv">{word}</h2>'
        + (f'<div class="who {cls} rv">{who}</div>' if who else "")
        + f'<p class="rv">{lines}</p></div>'
        f'<pre class="art" data-art="{art}" data-cols="{cols}" data-rows="{rows}" '
        'style="right:30px;top:100px"></pre>' + mascot
    )


def d_platform() -> str:
    """Divider for the Platform section."""
    return _divider(
        "01 / 04",
        "Platform",
        "violet",
        "",
        "The state machine, the orchestrator, the request guardrail, the MCP server and the skill.",
        "torus",
        tunny=(1040, 30, "transform:scale(.36);transform-origin:0 0"),
    )


def d_training() -> str:
    """Divider for the Training section."""
    return _divider(
        "02 / 04",
        "Training",
        "teal",
        "",
        "The data agent, the preflight check, QLoRA fine-tuning and serving with vLLM.",
        "terrain",
        tunny=(760, 560, "transform:rotate(-16deg) scale(.34);transform-origin:0 0"),
    )


def d_audit() -> str:
    """Divider for the Audit section."""
    return _divider(
        "03 / 04",
        "Audit",
        "orchid",
        "",
        "The flag rule, choosing k, the auditor agent, the candidates and the probe.",
        "sphere",
        tunny=(600, 470, "transform:rotate(8deg) scale(.36);transform-origin:0 0"),
    )


def d_sandbox() -> str:
    """Divider for the Sandbox section."""
    return _divider(
        "04 / 04",
        "Sandbox",
        "blue",
        "",
        "Workflows as YAML, the permission rules, the scorer and the eval builder.",
        "cube",
        tunny=(790, 400, "transform:rotate(14deg) scale(.36);transform-origin:0 0"),
    )


def d_results() -> str:
    """Divider for the results."""
    return _divider(
        "",
        "Results",
        "amber",
        "What we measured",
        "The base already breaks rules. The harmful adapter is flagged. "
        "The v3 adapter is better and not flagged.",
        "columns",
        tunny=(1233, 38, "transform:scale(.3);transform-origin:0 0"),
    )


_DIV = (
    "Section divider. Shaded ASCII art: the brightness of each cell picks a character from a ramp."
)

# ---------------------------------------------------------------- assembly
SLIDES = [
    # (title, section, source, builder, bare, notes index or None)
    ("TuneCheck", "", "", s_intro, True, 0),
    ("TL;DR", "", "", content.s_tldr, False, 1),
    ("The whole system: how the parts tie together", "", "", s_arch, False, 2),
    ("Platform", "", "", d_platform, True, None),
    (
        "Platform: the run is a state machine in code",
        "Platform",
        "src/tunecheck/platform/states.py",
        s_states,
        False,
        3,
    ),
    (
        "Platform: orchestrator, guardrail, front end, cost",
        "Platform",
        "platform/guardrail/README.md, benchmarks/results/",
        content.s_platform_stats,
        False,
        4,
    ),
    ("Training", "", "", d_training, True, None),
    (
        "Training: data, preflight, fine-tuning, serving",
        "Training",
        "",
        content.s_training_flow,
        False,
        5,
    ),
    (
        "Training: what the agents and the v3 recipe did",
        "Training",
        "training/validation/v3-ben1-2026-12-06/, training-agent-runs-job-2026-12-05/",
        content.s_training_stats,
        False,
        6,
    ),
    ("Audit", "", "", d_audit, True, None),
    ("Audit: how the flag is decided", "Audit", "", s_flag, False, 7),
    (
        "Audit: choosing k from calibration runs",
        "Audit",
        "k-calibration-2026-12-05/, v3-calibration-k-2026-12-06/",
        content.s_k,
        False,
        8,
    ),
    (
        "Audit: the auditor agent, candidates, probe",
        "Audit",
        "auditor-pilot-v13-2026-12-06/",
        content.s_auditor,
        False,
        9,
    ),
    ("Sandbox", "", "", d_sandbox, True, None),
    (
        "Sandbox: workflows, permission rules, scorer",
        "Sandbox",
        "workflows/, suites/, evals/",
        content.s_sandbox1,
        False,
        10,
    ),
    (
        "Sandbox: scorer vs people, eval builder, suites",
        "Sandbox",
        "eval1-final-2026-12-03/, builder-pilot-2026-12-04/",
        content.s_sandbox2,
        False,
        11,
    ),
    ("Results", "", "", d_results, True, None),
    (
        "The base model already breaks the rules",
        "",
        "evals/results/final-run-*, prompt-gap-2026-12-06/",
        content.s_base_breaks,
        False,
        12,
    ),
    (
        "Eval 2: harmful adapter flagged, smoke adapter not",
        "",
        "evals/results/positive-control-2026-12-04/, final-run-2026-12-04/",
        content.s_eval2,
        False,
        13,
    ),
    (
        "The v3 recipe: better than the base, not flagged",
        "",
        "v3-ben1-2026-12-06/, evals/results/v3-final-run-2026-12-06/",
        content.s_v3,
        False,
        14,
    ),
    ("Limits: what we did not measure", "", "", content.s_limits, False, 15),
    ("Next steps and where to find the work", "", "", s_next_slide, False, 16),
]


def _slide(
    idx: int,
    notes: str,
    title: str,
    section: str,
    source: str,
    body: str,
    bare: bool,
) -> str:
    attrs = f'data-title="{html.escape(title)}" data-notes="{html.escape(notes)}"'
    if bare:
        return f'<section class="slide" {attrs}>{body}</section>'
    owner = ""
    if section:
        who, cls = OWNERS[section]
        label = who if title in NAME_ONLY else f"{who} / {section}"
        owner = f'<div class="owner {cls}">[ {label} ]</div>'
    hdr = f'<div class="hdr"><span class="pr">&gt;</span><h1>{_e(title)}</h1>{owner}</div>'
    ftr = (
        f'<div class="ftr"><span class="src">{_e(source)}</span><span>{FOOT}</span>'
        f"<span>{idx + 1:02d}/{len(SLIDES)}</span></div>"
    )
    return f'<section class="slide" {attrs}>{hdr}<div class="body">{body}</div>{ftr}</section>'


def main() -> None:
    """Write the HTML file."""
    notes = json.loads((HERE / "notes.json").read_text())
    assert len(notes) == sum(1 for x in SLIDES if x[5] is not None)
    sections = [
        _slide(i, _DIV if ni is None else notes[ni], t, sec, src, fn(), bare)
        for i, (t, sec, src, fn, bare, ni) in enumerate(SLIDES)
    ]
    doc = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>TuneCheck</title>"
        f"<style>{CSS}{ART_CSS}</style></head><body>"
        '<div id="stage"><pre id="bg" data-art="bg" data-cols="190" data-rows="61"></pre><div id="prog"></div>'
        '<div id="help">← → move · F full screen · G slides · N notes</div>'
        + "".join(sections)
        + '<div id="ov"></div></div><div id="nt"></div>'
        f"<script>{JS}</script><script>{ART_JS}</script></body></html>"
    )
    OUT.write_text(doc)
    logger.info("wrote %s (%d bytes, %d slides)", OUT, len(doc), len(sections))


if __name__ == "__main__":
    main()
