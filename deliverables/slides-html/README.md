# Slides (HTML deck)

`tunecheck-slides.html` is the presentation: one self-contained file (no network, no libraries).
Open it in a browser and press `F` for full screen.

Keys: arrows, space or click = next and previous · `G` slide list · `N` speaker notes · `Home`/`End`.

Rebuild with `python build_html.py` (standard library only). `ascii.py` draws the box diagrams
on a character grid, `tunny.py` draws the mascot, `theme.py` holds the CSS and JavaScript,
`notes.json` holds the speaker notes, `qr.txt` is the repository QR code in text.

Tunny is a hooded one-eyed entity with five arms, one for each agent (data, training,
orchestrator, eval builder, auditor). The deck has the same 18 slides and numbers as the
`.pptx` version in `../slides/`.
