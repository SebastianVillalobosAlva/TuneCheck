"""Build poster.html from poster.template.html, then render poster.pdf and poster.png.

Usage (from this directory):
    NODE_PATH=$(npm root -g) uv run --with segno python build_poster.py
Needs Playwright with Chromium (npm `playwright`, run through node).
"""

import io
import logging
import re
import subprocess
from pathlib import Path

import segno

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/gu-dsan6725/fall-2026-final-project-team-04"

RENDER_JS = """
const { chromium } = require('playwright');
(async () => {
  const [html, pdf, png] = process.argv.slice(2);
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 4608, height: 3456 } });
  await p.goto('file://' + html);
  await p.pdf({ path: pdf, width: '48in', height: '36in', printBackground: true });
  await p.screenshot({ path: png });
  await b.close();
})();
"""


def _qr_svg(
    url: str,
) -> str:
    """Return an inline SVG for a QR code of the URL."""
    buf = io.BytesIO()
    segno.make(url, error="m").save(
        buf, kind="svg", scale=1, border=0, dark="#3b4217", xmldecl=False, svgns=True
    )
    svg = buf.getvalue().decode()
    match = re.search(r'width="(\d+)" height="(\d+)"', svg)
    if match is None:
        raise ValueError("QR code SVG has no width and height to turn into a viewBox")
    return svg.replace(match.group(0), f'viewBox="0 0 {match.group(1)} {match.group(2)}"', 1)


def main() -> None:
    """Fill the template, write poster.html, render the PDF and a preview PNG."""
    html = (HERE / "poster.template.html").read_text().replace("__QR_REPO__", _qr_svg(REPO_URL))
    out = HERE / "poster.html"
    out.write_text(html)
    script = HERE / ".render.js"
    script.write_text(RENDER_JS)
    try:
        subprocess.run(
            [
                "node",
                str(script),
                str(out),
                str(HERE / "poster.pdf"),
                str(HERE / "poster-preview.png"),
            ],
            check=True,
        )
    finally:
        script.unlink(missing_ok=True)
    logging.info("wrote poster.html, poster.pdf, poster-preview.png")


if __name__ == "__main__":
    main()
