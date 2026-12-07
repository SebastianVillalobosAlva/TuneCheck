# Slides

15 to 20 slides, PDF in this directory.

Problem, approach, architecture, results, demo. A diagram someone can read from the back
of the room, and your eval numbers with the baseline next to them.

15 minutes per team at the final presentation: roughly 10 to talk and 5 for questions.
Every member participates.

## Files

- `tunecheck-slides.pptx`: the editable deck (18 slides, dark navy and teal theme, speaker notes on every slide).
- `tunecheck-slides.pdf`: PDF export for the course submission.
- `build_slides.py`: rebuilds the deck. `python deliverables/slides/build_slides.py` (needs
  `python-pptx` and `qrcode`), then
  `soffice --headless --convert-to pdf tunecheck-slides.pptx` from this directory.

Dashed "PENDING" boxes mark results not in yet (v3 flag with a chosen k, v3 controls and k,
the MCP run with v3, demo video link). The numbers come from the poster, the paper draft and
PR #248 results; replace the placeholders when those are final.

Theme: dark navy base with an electric teal accent and coral for pending items. `assets/` holds
Tunny, the mascot (a tuna with a tuning-fork tail): `tunny.svg` (source) and the PNGs the
slides use.
