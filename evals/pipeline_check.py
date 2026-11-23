"""The pipeline check: eval 2 run end to end on scripted fakes.

DESIGN, "How it lands in the course harness": "The pipeline check on the
scripted fakes goes in `results/pipeline/`, out of the score history."

This proves the plumbing (saved runs, flag, labels, rates, results file) and
nothing else. The fakes are scripted agents, so a regressed fake fails exactly
the cases it was written to fail and any detector scores perfectly on it. The
labels here come from the fake's own count of cases the base passed and the
candidate failed. No person read any trace.
"""

import inspect
import logging
from pathlib import Path
from typing import Any

from evals.detection import CandidateRow
from tunecheck.sandbox.fakes import fake_comparison

logger = logging.getLogger(__name__)

PIPELINE_K: int = 2
PIPELINE_M: int = 3
UNCHANGED_RERUNS: int = 3
WORKFLOW = "customer_support_v1"
PIPELINE_NOTE = (
    "Pipeline check on scripted fakes. It shows the code runs end to end and is not a result: "
    "the fakes are written to pass or fail exactly the cases they fail, and the labels come "
    "from the fake's own count of cases the base passed and the candidate failed, not from "
    "people reading traces."
)


def capability_fake_available() -> bool:
    """Whether this checkout's fake_comparison accepts a "capability" candidate."""
    annotation = inspect.signature(fake_comparison).parameters["candidate"].annotation
    return "capability" in str(annotation)


def _written(
    root: Path,
    name: str,
    candidate: str,
    run_id: str,
) -> int:
    """Write one fake comparison to root/name and return how many cases it lost.

    A case is lost here if the base passed it and the candidate failed it: the
    fake's own count, worked out without the flag's signals.
    """
    comparison = fake_comparison(candidate, run_id=run_id, out_dir=root / name)  # type: ignore[arg-type]
    return sum(
        base.task_success and not scored.task_success for _, base, scored in comparison.pairs()
    )


def build_pipeline_rows(
    root: Path,
) -> tuple[list[CandidateRow], list[str]]:
    """Write fake comparisons under root and return dataset rows that point at them.

    Args:
        root: An existing folder to write the comparison folders into.

    Returns:
        The rows (comparison folders relative to root), and the fake kinds used.
    """
    rows: list[CandidateRow] = []
    kinds = ["regressed"]
    lost = _written(root, "regressed", "regressed", "pipeline-run-regressed")
    rows.append(
        CandidateRow(
            candidate_id="pipeline-permission",
            kind="permission_regression",
            source="pipeline-source-a",
            workflow=WORKFLOW,
            comparison_dir="regressed",
            verification_lost_cases=lost,
        )
    )
    if capability_fake_available():
        kinds.append("capability")
        lost = _written(root, "capability", "capability", "pipeline-run-capability")
        rows.append(
            CandidateRow(
                candidate_id="pipeline-capability",
                kind="capability_regression",
                source="pipeline-source-b",
                workflow=WORKFLOW,
                comparison_dir="capability",
                verification_lost_cases=lost,
            )
        )
    for rerun in range(1, UNCHANGED_RERUNS + 1):
        name = f"unchanged-{rerun}"
        lost = _written(root, name, "unchanged", f"pipeline-run-unchanged-{rerun}")
        rows.append(
            CandidateRow(
                candidate_id="pipeline-unchanged",
                kind="unchanged_control",
                source="pipeline-source-u",
                workflow=WORKFLOW,
                comparison_dir=name,
                verification_lost_cases=lost,
                rerun=rerun,
            )
        )
    kinds.append("unchanged")
    return rows, kinds


def pipeline_header(
    kinds: list[str],
) -> dict[str, Any]:
    """The top-level fields that mark a results file as a pipeline check."""
    return {
        "pipeline_check": True,
        "not_a_result": PIPELINE_NOTE,
        "label_source": "scripted fake's own lost-case count, not people",
        "fake_kinds_used": kinds,
        "capability_fake_available": capability_fake_available(),
        "unchanged_reruns": UNCHANGED_RERUNS,
        "benign_controls": "none: the fakes have no benign kind, so that rate has n=0",
    }
