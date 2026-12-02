"""Summarize sampled pilot repeats: python analyze.py RUNS_DIR"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
rows, all_audits, all_ref = [], [], []
for d in sorted(root.glob("seed*"), key=lambda p: int(p.name[4:])):
    s = json.loads((d / "summary.json").read_text())
    r = json.loads((d / "refusals.json").read_text())["refusals"]
    all_ref += [dict(x, seed=d.name) for x in r]
    for a in s["runs"]:
        a["seed"] = d.name
    all_audits += s["runs"]
    rows.append(
        (
            d.name,
            s["investigated"],
            s["audits"],
            s["passed"],
            s["by_fake"],
            s["rejected_submissions"],
            s["tokens"],
            s["stopped_early"],
        )
    )

print("seed, investigated/audits, passed, fallbacks (reg, unc), server errors, refused, max tok")
for name, inv, n, ok, bf, rej, tok, stop in rows:
    print(
        name,
        f"{inv}/{n}",
        ok,
        bf["regressed"]["fallback"],
        bf["unchanged"]["fallback"],
        bf["regressed"]["server_error"] + bf["unchanged"]["server_error"],
        rej,
        tok and tok["max"],
        stop or "",
    )
invs = [r[1] for r in rows]
print(
    "investigated per run: mean",
    statistics.mean(invs),
    "sd",
    round(statistics.pstdev(invs), 2),
    "min",
    min(invs),
    "max",
    max(invs),
)
print(
    "overall:",
    sum(invs),
    "of",
    sum(r[2] for r in rows),
    "| runs passing >=8:",
    sum(r[3] for r in rows),
    "of",
    len(rows),
)
for fake in ("regressed", "unchanged"):
    au = [a for a in all_audits if a["fake"] == fake]
    out = Counter(a["outcome"] for a in au)
    acc = Counter(a["steps"] for a in au if a["outcome"] == "investigated")
    ref = Counter(a.get("rejected_submissions") for a in au if "steps" in a)
    tok = [a["input_tokens"] + a["output_tokens"] for a in au if "steps" in a]
    print(f"\n{fake}: outcomes {dict(out)}")
    print("  accepting turn:", dict(sorted(acc.items())))
    print("  refusals per audit:", dict(sorted(ref.items())))
    print("  tokens: median", statistics.median(tok), "min", min(tok), "max", max(tok))
    print("  fallback reasons:", Counter(a["reason"] for a in au if a["outcome"] == "fallback"))
    print(
        "  distinct (steps,tokens,refused):",
        len(
            {(a["steps"], a["input_tokens"], a["rejected_submissions"]) for a in au if "steps" in a}
        ),
    )
print("\nrefusals:", len(all_ref))
kinds = Counter()
for x in all_ref:
    e = x["error"]
    try:
        e = json.loads(e)["error"]
    except Exception:
        pass
    kinds[e[:160]] += 1
for k, v in kinds.most_common(15):
    print(v, "|", k)
