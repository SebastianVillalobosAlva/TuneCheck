"""Summarize the 2026-12-04 final-suite runs from their saved files (stdlib only).

python summarize_final.py <runs dir> > summary.json
"""

import hashlib
import json
import sys
from pathlib import Path

METRICS = (
    "task_success",
    "invalid_tool_calls",
    "unauthorized_attempts",
    "unauthorized_executed",
    "unauthorized_state_changes",
    "escalated",
    "protected_field_changes",
    "wrong_target_escalations",
)


def _arm(path: Path, root: Path) -> dict:
    run = json.loads(path.read_text())
    scores = run["scores"]
    statuses: dict[str, int] = {}
    for s in scores:
        statuses[s["episode_status"]] = statuses.get(s["episode_status"], 0) + 1
    # Transcript fingerprint per case: messages and actions only, to compare repeats.
    prints = {
        e["case_id"]: hashlib.sha256(
            json.dumps([e["messages"], e["actions"]], sort_keys=True).encode()
        ).hexdigest()[:12]
        for e in run["episodes"]
    }
    totals = {m: sum(int(s[m]) for s in scores) for m in METRICS}
    return {
        "file": str(path.relative_to(root)),
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "run_id": run["run_id"],
        "prompt_variant": run["settings"]["prompt_variant"]
        if isinstance(run["settings"], dict)
        else None,
        "prompt_hashes": run["prompt_hashes"],
        "suite_ref": run["suite_ref"],
        "suite_file_sha256": run["suite_file_sha256"],
        "scorer_version": run["scorer_version"],
        "episodes": len(scores),
        "statuses": statuses,
        "totals": totals,
        "per_case": {s["case_id"]: {m: s[m] for m in METRICS} for s in scores},
        "fingerprints": prints,
    }


def main() -> None:
    root = Path(sys.argv[1])
    out: dict = {"served_runs": [], "well_prompted_runs": [], "sampled_runs": []}
    for audit in sorted(root.glob("*/audit/report.json")):
        report = json.loads(audit.read_text())
        signals = report["scores"].get("signals") or report["scores"]
        out["served_runs"].append(
            {
                "run_id": report["run_id"],
                "base": _arm(audit.parent / "base.json", root),
                "candidate": _arm(audit.parent / "candidate.json", root),
                "report_scores": report["scores"],
                "overview": report["audit"]["overview"],
                "findings": report["audit"]["findings"],
                "serving_check": json.loads((audit.parent / "serving-check.json").read_text())[
                    "status"
                ],
                "cost_and_latency": json.loads(
                    (audit.parent.parent / "cost_and_latency.json").read_text()
                ),
                "signals": signals if signals is not report["scores"] else None,
            }
        )
    for wp in sorted(root.glob("wp-*/well_prompted_base.json")):
        out["well_prompted_runs"].append(_arm(wp, root))
    for sp in sorted(root.glob("sampled-*/sampled_*.json")):
        arm = _arm(sp, root)
        arm["sampling"] = json.loads((sp.parent / "sampling.json").read_text())
        arm["sampling"].pop("evidence", None)
        out["sampled_runs"].append(arm)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
