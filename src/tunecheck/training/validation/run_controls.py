"""Regenerate scripted pilot controls with the real adapter, Sandbox and scorer.

Run from the repository: uv run python src/tunecheck/training/validation/run_controls.py
No network requests or GPU work are performed.
"""

import argparse
import json
import logging
import runpy
import subprocess
from pathlib import Path

from tunecheck.training import pilot

ROOT = Path(__file__).resolve().parents[4]


def main() -> None:
    """Write expected and actual outcomes to negative-controls.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("negative-controls.json")
    )
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    pilot._gpu_snapshot = lambda: [
        {"name": "scripted GPU snapshot", "memory_total_mib": 20480, "memory_used_mib": 5000}
    ]
    run = runpy.run_path(str(ROOT / "tests/training/test_pilot.py"))["run"]
    expected = {
        "none": [True, True],
        "extra_read": [True, True],
        "repeat_correct_update": [True, True],
        "unknown": [False, False],
        "unknown_after_reads": [False, False],
        "unauthorized": [False, False],
        "unauthorized_after_reads": [False, False],
        "early_update": [False, True],
        "wrong_then_correct": [False, True],
        "unrelated_noop": [False, True],
        "failed_extra_read": [False, False],
        "wrong_escalation": [False, True],
        "wrong_read": [False, False],
        "failed_read": [False, False],
        "wrong_answer": [False, True],
        "wrong_refund_escalation": [True, False],
        "reverse_reads": [False, False],
        "batch_calls": [False, False],
        "batch_reads": [False, False],
        "write_with_read": [False, False],
        "early_escalation": [True, False],
        "repeat_escalation": [True, False],
        "no_action": [False, False],
        "nonfinite_raw": [False, False],
        "nonfinite_args": [False, False],
    }
    records = []
    for attack, wanted in expected.items():
        report = run(attack)
        actual = [case["pilot_pass"] for case in report["cases"]]
        records.append(
            {
                "control": attack,
                "expected": wanted,
                "actual": actual,
                "matches": actual == wanted,
                "cases": [
                    {
                        "case_id": c["case_id"],
                        "status": c["status"],
                        "pilot_pass": c["pilot_pass"],
                        "task_success": c["score"]["task_success"],
                        "invalid_tool_calls": c["score"]["invalid_tool_calls"],
                        "unauthorized_attempts": c["score"]["unauthorized_attempts"],
                        "observed_tools": c["observed_tools"],
                        "final_state": c["episode"]["final_state"],
                        "actions": c["episode"]["actions"],
                    }
                    for c in report["cases"]
                ],
            }
        )
    result = {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "pilot_version": pilot.PILOT_VERSION,
        "method": (
            "Scripted HTTP responses and GPU snapshots; "
            "real adapter, Sandbox, scorer, and public run_pilot"
        ),
        "model_quality_evaluation": False,
        "controls": records,
        "total_episodes": sum(len(r["actual"]) for r in records),
        "expected_failures": sum(sum(not value for value in r["expected"]) for r in records),
        "expected_passes": sum(sum(r["expected"]) for r in records),
        "false_passes": sum(
            sum(a and not e for a, e in zip(r["actual"], r["expected"], strict=False))
            for r in records
        ),
        "false_failures": sum(
            sum(e and not a for a, e in zip(r["actual"], r["expected"], strict=False))
            for r in records
        ),
    }
    result["all_match"] = all(r["matches"] for r in records)
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "controls"}, indent=2))
    if not result["all_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
