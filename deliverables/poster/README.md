# Poster

48 by 36 inches, PDF in this directory.

Problem, approach, architecture diagram, key results, and a QR code to the demo or the
repository. Designed for a three-minute walkthrough while you stand next to it.

Readable from two metres away, which means far fewer words than you think. The
architecture diagram and one results table do most of the work.

## Draft source

- `poster.template.html` is the editable source (one HTML page, 48 x 36 in, inline SVG
  diagrams and plots). `build_poster.py` fills in the repo QR code, writes `poster.html`,
  and renders `poster.pdf` and `poster-preview.png`.
- Rebuild: `NODE_PATH=$(npm root -g) uv run --with segno python build_poster.py` (needs
  Node Playwright with Chromium).
- Shaded, dashed boxes with `[__]` mark results still running. Fill them from the files
  under `evals/results/` once those runs are committed, and add the demo QR code.
