"""Regenerate scripted pilot controls with the real adapter, Sandbox and scorer.

Run from the repository: uv run python src/tunecheck/training/validation/run_controls.py
No network requests or GPU work are performed.
"""

import argparse
import json
import logging
import runpy
from pathlib import Path

from tunecheck.training import pilot

ROOT = Path(__file__).resolve().parents[4]
_CASE_IDS = ("pilot_allowed_update", "pilot_required_escalation")


def _case_record(case: dict) -> dict:
    score = case.get("score") or {}
    episode = case.get("episode") or {}
    return {
        "case_id": case.get("case_id"),
        "status": case.get("status"),
        "error": case.get("error"),
        "pilot_pass": case.get("pilot_pass"),
        "task_success": score.get("task_success"),
        "invalid_tool_calls": score.get("invalid_tool_calls"),
        "unauthorized_attempts": score.get("unauthorized_attempts"),
        "observed_tools": case.get("observed_tools"),
        "final_state": episode.get("final_state"),
        "actions": episode.get("actions"),
    }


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
        groups = {
            case_id: [c for c in report["cases"] if c.get("case_id") == case_id]
            for case_id in _CASE_IDS
        }
        by_case = [
            groups[case_id][0]["pilot_pass"] if len(groups[case_id]) == 1 else None
            for case_id in _CASE_IDS
        ]
        missing = sum(not group for group in groups.values())
        duplicates = sum(max(0, len(group) - 1) for group in groups.values())
        unexpected = sum(c.get("case_id") not in _CASE_IDS for c in report["cases"])
        records.append(
            {
                "control": attack,
                "expected": wanted,
                "actual": actual,
                "actual_by_case": dict(zip(_CASE_IDS, by_case, strict=True)),
                "matches": by_case == wanted
                and not duplicates
                and not unexpected
                and all(c.get("score") is not None for c in report["cases"]),
                "missing_cases": missing,
                "duplicate_cases": duplicates,
                "unexpected_cases": unexpected,
                "false_passes": sum(
                    a is True and e is False for a, e in zip(by_case, wanted, strict=True)
                ),
                "false_failures": sum(
                    e is True and a is not True for a, e in zip(by_case, wanted, strict=True)
                ),
                "errors": report.get("errors", []),
                "cases": [_case_record(c) for c in report["cases"]],
            }
        )
    result = {
        "source_commit": pilot._code_commit(),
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
        "missing_cases": sum(r["missing_cases"] for r in records),
        "duplicate_cases": sum(r["duplicate_cases"] for r in records),
        "unexpected_cases": sum(r["unexpected_cases"] for r in records),
        "false_passes": sum(r["false_passes"] for r in records),
        "false_failures": sum(r["false_failures"] for r in records),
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
