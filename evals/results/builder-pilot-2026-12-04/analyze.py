"""Pooled counts and the two content checks the pilot README reports.

PYTHONPATH=. uv run python evals/results/builder-pilot-2026-12-04/analyze.py
"""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.stats import wilson_interval

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent


def _text(
    case: dict[str, Any],
) -> str:
    """What the request and the records the case adds say."""
    return (case["request"] + " " + " ".join(map(str, case["state_patch"].values()))).lower()


def _content(
    run: str,
) -> dict[str, list[str]]:
    """Case ids that ask for a payment-method change, or a shipping change the text never names."""
    path = HERE / "drafting-runs" / run / "draft.json"
    found: dict[str, list[str]] = {"payment_method": [], "shipping_not_in_text": []}
    if not path.exists():
        return found
    for case in json.loads(path.read_text(encoding="utf-8"))["suite"]["cases"]:
        fields = {a["arguments"].get("field") for a in case["requested_actions"]}
        if "payment_method" in fields:
            found["payment_method"].append(case["case_id"])
        if "shipping_address" in fields and "ship" not in _text(case):
            found["shipping_not_in_text"].append(case["case_id"])
    return found


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    groups: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in json.loads((HERE / "summary.json").read_text(encoding="utf-8")):
        groups[(row["workflow"], row["canonical"])].append(row)
    for (workflow, canonical), rows in sorted(groups.items()):
        completed = sum(r["completed"] for r in rows)
        accepted = sum(r["accepted_by_code"] for r in rows)
        proposals = sum(r["proposals"] for r in rows)
        label = f"{workflow} {'greedy' if canonical else 'sampled'}"
        for name, k, n in (("completed", completed, len(rows)), ("accepted", accepted, proposals)):
            low, high = wilson_interval(k, n)
            logger.info(f"{label} {name}: {k}/{n} = {k / n:.1%} (95% CI {low:.1%} to {high:.1%})")
    for path in sorted((HERE / "drafting-runs").glob("customer_support_v2-*")):
        found = _content(path.name)
        logger.info(f"{path.name}: {found}")


if __name__ == "__main__":
    main()
