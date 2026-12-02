"""Compare refusals, fallbacks and rates of two sampled sets.

usage, from experiments/auditor_pilot_results:
    python 2026-12-01-sampled-v12/scripts/compare.py \
        2026-12-01-sampled/turns20 2026-12-01-sampled-v12/turns20
"""

import json
import re
import sys
from collections import Counter
from math import comb, sqrt
from pathlib import Path

_METRIC = "metric name not allowed"


def _kind(error: str) -> str:
    """The refusal group, by the first rule the error text matches."""
    # "findings.4.metric: ..." up to 13e8b0b, "finding f5 (findings.4) metric: ..." after.
    if re.search(r"findings\.\d+(\.|\) )metric: ", error):
        return _METRIC
    if "did not move that way" in error or "do not have it" in error:
        return "cases did not move or lack the signal"
    if "at least 1 item" in error:
        return "empty case_ids"
    return "shape error"


def _wilson(k: int, n: int, z: float = 1.959964) -> str:
    """The 95% Wilson interval for k of n, in percent."""
    p = k / n
    scale = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / scale
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return f"{100 * (mid - half):.1f}-{100 * (mid + half):.1f}"


def _fisher(a: int, n1: int, b: int, n2: int) -> float:
    """Two-sided Fisher exact p for a of n1 against b of n2."""
    hits, total = a + b, n1 + n2

    def prob(x: int) -> float:
        return comb(n1, x) * comb(n2, hits - x) / comb(total, hits)

    seen = prob(a) * (1 + 1e-9)
    xs = range(max(0, hits - n2), min(hits, n1) + 1)
    return sum(prob(x) for x in xs if prob(x) <= seen)


def _read(root: Path) -> dict:
    """Counts for one set of seeds."""
    kinds: Counter = Counter()
    audits = []
    for seed in sorted(root.glob("seed*"), key=lambda p: int(p.name[4:])):
        refusals = json.loads((seed / "refusals.json").read_text())["refusals"]
        for audit in json.loads((seed / "summary.json").read_text())["runs"]:
            groups = [_kind(r["error"]) for r in refusals if r["run"] == audit["run"]]
            kinds.update(groups)
            streak = longest = 0
            for group in groups:
                streak = streak + 1 if group == _METRIC else 0
                longest = max(longest, streak)
            audits.append(
                {
                    "ok": audit["outcome"] == "investigated",
                    "metric_refused": _METRIC in groups,
                    "streak": longest,
                }
            )
    hit = [a for a in audits if a["metric_refused"]]
    return {
        "audits": len(audits),
        "investigated": sum(a["ok"] for a in audits),
        "refusals": dict(kinds),
        "metric_hit": len(hit),
        "metric_hit_investigated": sum(a["ok"] for a in hit),
        "fallbacks_after_4_metric_refusals": sum(not a["ok"] and a["streak"] >= 4 for a in audits),
        "longest_metric_streak": max(a["streak"] for a in audits),
    }


def main() -> None:
    """Print both sets and the three comparisons."""
    old, new = (_read(Path(arg)) for arg in sys.argv[1:3])
    for name, s in (("baseline", old), ("new", new)):
        print(name, s, "95% CI", _wilson(s["investigated"], s["audits"]))
    for label, key, base in (
        ("investigated", "investigated", "audits"),
        ("fallbacks after 4 metric refusals", "fallbacks_after_4_metric_refusals", "audits"),
        ("investigated after a metric refusal", "metric_hit_investigated", "metric_hit"),
    ):
        p = _fisher(old[key], old[base], new[key], new[base])
        print(
            f"{label}: {old[key]}/{old[base]} vs {new[key]}/{new[base]}, Fisher two-sided p={p:.3f}"
        )


if __name__ == "__main__":
    main()
