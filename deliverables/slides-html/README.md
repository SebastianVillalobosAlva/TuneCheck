# Slides (HTML deck)

`tunecheck-slides.html` is the presentation: one self-contained file (no network, no libraries).
Open it in a browser and press `F` for full screen.

Keys: arrows, space or click = next and previous · `G` slide list · `N` speaker notes · `Home`/`End`.

Rebuild with `python build_html.py` (standard library only). `ascii.py` draws the box diagrams
on a character grid, `art.py` draws the shaded ASCII art (a brightness per cell picks a
character from " .:-=+*#%@": Tunny, a torus, a loss surface, a lens, a cube, columns), `theme.py` holds the CSS and JavaScript,
`notes.json` holds the speaker notes, `qr.txt` is the repository QR code in text.

Tunny is a hooded one-eyed entity with five arms, one for each agent (data, training,
orchestrator, eval builder, auditor), drawn as shaded text and animated. The deck has 20 slides (15 content slides and 5 section dividers). A PDF copy (one page per slide, rendered in Chromium at 1600x900) is in
`../slides/tunecheck-slides.pdf`. The speaker notes (`N`) open in a panel below the slide, not over it.
