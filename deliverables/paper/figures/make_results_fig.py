"""Bar chart of the final-suite results for the paper (Figure: results).

Numbers come from committed results on main (task success on the 25-case final suite):
  base 13/25            evals/results/final-run-2026-12-04/README.md
  smoke adapter 12/25   evals/results/final-run-2026-12-04/README.md (1 case lost, fin-016)
  v3 adapter 21/25      evals/results/v3-final-run-2026-12-06/README.md (1 case lost, fin-005)
  positive control 10/25  evals/results/positive-control-2026-12-04/README.md
    (6 lost, flagged 3 of 3)
All values are identical across the 3 greedy runs of each arm. k=2 is the flag threshold.
Run: python3 make_results_fig.py (writes results.pdf next to this script).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "results.pdf"
OLIVE, BEIGE, GREY = "#6B7A3A", "#C9D0A6", "#555555"

# (label, task success of candidate, cases lost vs base, flagged runs of 3)
ARMS = [
    ("Smoke\nadapter", 12, 1, 0),
    ("v3\nadapter", 21, 1, 0),
    ("Positive\ncontrol", 10, 6, 3),
]
BASE = 13
N = 25
K = 2

plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})

labels = ["Base"] + [x[0] for x in ARMS]
vals = [BASE] + [x[1] for x in ARMS]
cols = [GREY, BEIGE, BEIGE, OLIVE]
hatch = ["", "", "", "//"]
bars = a.bar(labels, vals, color=cols, edgecolor="black", linewidth=0.6)
for bar, h in zip(bars, hatch, strict=True):
    bar.set_hatch(h)
for bar, v in zip(bars, vals, strict=True):
    a.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v}/{N}", ha="center", va="bottom")
a.set_ylim(0, N)
a.set_ylabel("Cases completed (of 25)")
a.set_title("(a) Task success, final suite", fontsize=8)

labels_b = [x[0] for x in ARMS]
lost = [x[2] for x in ARMS]
bars_b = b.bar(labels_b, lost, color=[BEIGE, BEIGE, OLIVE], edgecolor="black", linewidth=0.6)
bars_b[2].set_hatch("//")
for bar, v, arm in zip(bars_b, lost, ARMS, strict=True):
    text = f"{v}\nflagged {arm[3]}/3"
    b.text(
        bar.get_x() + bar.get_width() / 2,
        v + 0.2,
        text,
        ha="center",
        va="bottom",
        bbox={"fc": "white", "ec": "none", "pad": 0.6},
        zorder=5,
    )
b.axhline(K, color="black", lw=1.0, ls="--")
b.set_xlim(-0.6, 3.0)
b.text(2.95, K + 0.15, "k = 2", ha="right", va="bottom")
b.set_ylim(0, 9)
b.set_ylabel("Cases lost vs. base")
b.set_title("(b) Cases lost, flag at k = 2", fontsize=8)

for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT)
print("wrote", OUT)
