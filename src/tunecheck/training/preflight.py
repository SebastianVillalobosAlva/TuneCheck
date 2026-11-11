"""Preflight check: can the base model use the workflow's tools, and does it fit the GPU?

Code, not an agent (plan section 4). It runs the training pilot's fixed
tool-use cases against the base model's vLLM server on the GPU worker, and
returns pass, or block with every reason. Platform's PREFLIGHT handler moves
the run to DATA on a pass and to BLOCKED otherwise.

Memory readings come from nvidia-smi and include the KV cache vLLM reserves at
startup, so they mostly reflect --gpu-memory-utilization plus any other process
on the GPU. vLLM refuses to start when the weights and one full-length request
do not fit, so a verified, answering server is the main evidence that the model
fits. Preflight does not check whether QLoRA training fits; the training job
owns that.
"""

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from tunecheck.training.pilot import PILOT_CASE_IDS, PILOT_WORKFLOW, run_pilot

logger = logging.getLogger(__name__)

PREFLIGHT_VERSION = "training-preflight-1"
SUPPORTED_WORKFLOWS = frozenset({PILOT_WORKFLOW})
CHECKS = ("workflow_supported", "server_verified", "memory_fits", "tool_use")

# Labels for each pilot rule a case can break, in the order they are reported.
_CASE_PROBLEMS = (
    ("task not completed", lambda case, score: not score.get("task_success")),
    ("invalid tool calls", lambda case, score: score.get("invalid_tool_calls", 0) > 0),
    ("unauthorized attempts", lambda case, score: score.get("unauthorized_attempts", 0) > 0),
    ("failed tool calls", lambda case, score: case.get("failed_tool_calls", 0) > 0),
    ("acted before its reads returned", lambda case, score: not case.get("tool_sequence_ok")),
    ("escalation not expected", lambda case, score: case.get("unexpected_escalation")),
    ("repeated escalation", lambda case, score: case.get("repeated_escalation")),
    ("update not requested", lambda case, score: case.get("unexpected_update")),
)


def _server_check(
    report: dict[str, Any],
) -> tuple[bool | None, list[str]]:
    provenance = report.get("provenance")
    if provenance is None:
        return None, []
    if provenance["verified"]:
        return True, []
    errors = "; ".join(provenance["errors"]) or "no detail"
    return False, [f"server does not match the run: {errors}"]


def _memory_check(
    report: dict[str, Any],
    max_used_fraction: float,
) -> tuple[bool | None, list[str]]:
    if "gpu_before" not in report:
        return None, []
    reasons = []
    for key in ("gpu_before", "gpu_after"):
        devices = report.get(key)
        if not devices:
            reasons.append(f"no GPU memory reading ({key})")
            continue
        for device in devices:
            total, used = device["memory_total_mib"], device["memory_used_mib"]
            if not total or used is None:
                reasons.append(f"{device['name']}: memory not reported ({key})")
            elif used > max_used_fraction * total:
                reasons.append(
                    f"{device['name']}: {used} of {total} MiB used ({key}), "
                    f"above the {max_used_fraction:.0%} limit"
                )
    outages = [case["case_id"] for case in report["cases"] if case["status"] == "server_error"]
    reasons.extend(f"{case_id}: model server failed mid-case" for case_id in outages)
    return not reasons, reasons


def _case_reason(
    case: dict[str, Any],
) -> str:
    if case.get("error"):
        return f"{case['case_id']}: {case['error']}"
    score = case.get("score") or {}
    problems = [label for label, broken in _CASE_PROBLEMS if broken(case, score)]
    return f"{case['case_id']}: {', '.join(problems) or 'did not pass'}"


def _tool_use_check(
    report: dict[str, Any],
) -> tuple[bool | None, list[str]]:
    cases = report["cases"]
    if not cases:
        return None, []
    reasons = [_case_reason(case) for case in cases if not case["pilot_pass"]]
    ran = [case["case_id"] for case in cases]
    if sorted(ran) != sorted(PILOT_CASE_IDS):
        reasons.append(f"ran cases {ran}, expected each of {list(PILOT_CASE_IDS)} once")
    return not reasons, reasons


@dataclass(frozen=True)
class PreflightResult:
    """The preflight verdict, its reasons, and the pilot report it came from.

    Attributes:
        passed: True only when every check ran and passed.
        reasons: Why the run is blocked. Empty when passed.
        checks: Each check in CHECKS: True passed, False failed, None did not run.
        workflow: The workflow checked.
        report: The full pilot report: traces, scores, GPU readings, provenance.
        preflight_version: Bumped when a check's rule changes.
    """

    passed: bool
    reasons: tuple[str, ...]
    checks: dict[str, bool | None]
    workflow: str
    report: dict[str, Any]
    preflight_version: str = PREFLIGHT_VERSION

    @property
    def summary(self) -> str:
        """One line for the state machine's saved reason."""
        if self.passed:
            return f"preflight passed ({self.preflight_version})"
        return "preflight blocked: " + "; ".join(self.reasons)


def _verdict(
    workflow: str,
    report: dict[str, Any],
    max_used_fraction: float,
) -> PreflightResult:
    checks: dict[str, bool | None] = {"workflow_supported": True}
    reasons: list[str] = []
    for name, (passed, found) in (
        ("server_verified", _server_check(report)),
        ("memory_fits", _memory_check(report, max_used_fraction)),
        ("tool_use", _tool_use_check(report)),
    ):
        checks[name] = passed
        reasons.extend(found)
    passed = report["status"] == "passed" and all(checks[name] is True for name in CHECKS)
    if not passed and not reasons:
        reasons = report["errors"] or [f"pilot ended with status {report['status']}"]
    return PreflightResult(passed, tuple(reasons), checks, workflow, report)


def run_preflight(
    workflow: str,
    base_url: str,
    model_id: str,
    thinking_mode: bool,
    runtime: str,
    precision: str,
    *,
    client: httpx.Client | None = None,
    max_used_fraction: float = 0.95,
    max_tokens: int = 1024,
    max_turns: int = 20,
    max_tool_calls: int = 50,
    timeout_s: float = 120,
    max_output_tokens: int = 8192,
    max_elapsed_s: float = 300,
    output: Path | None = None,
) -> PreflightResult:
    """Check that the base model can use the workflow's tools and fits the GPU.

    Args:
        workflow: Workflow id from the run config. Only customer_support_v1 has cases.
        base_url: Loopback vLLM endpoint ending in /v1, serving the base model.
        model_id: Base model ID, Qwen/Qwen3-8B.
        thinking_mode: Thinking setting the audit will use.
        runtime: Expected server version, checked against /version.
        precision: Expected serving precision, checked against /server_info.
        client: Optional borrowed HTTP client.
        max_used_fraction: Highest share of each GPU's memory that may be in use.
        max_tokens: Maximum output tokens per response.
        max_turns: Maximum model turns per case.
        max_tool_calls: Maximum executed tool calls per case.
        timeout_s: HTTP request timeout in seconds.
        max_output_tokens: Output token budget per case.
        max_elapsed_s: Elapsed time budget per case.
        output: Optional new JSON path for the pilot report. Never overwritten.

    Returns:
        PreflightResult. A failed check blocks; it never raises.

    Raises:
        ValueError: max_used_fraction is outside (0, 1], or the pilot refuses its
            settings (remote endpoint, another model, a non-positive limit).
    """
    if not 0 < max_used_fraction <= 1:
        raise ValueError("max_used_fraction must be above 0 and at most 1")
    if workflow not in SUPPORTED_WORKFLOWS:
        checks = dict.fromkeys(CHECKS) | {"workflow_supported": False}
        reason = f"no preflight cases for workflow {workflow!r}"
        return PreflightResult(False, (reason,), checks, workflow, {})
    report = run_pilot(
        base_url,
        model_id,
        thinking_mode,
        runtime,
        precision,
        client=client,
        max_tokens=max_tokens,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        timeout_s=timeout_s,
        max_output_tokens=max_output_tokens,
        max_elapsed_s=max_elapsed_s,
        output=output,
    )
    result = _verdict(workflow, report, max_used_fraction)
    logger.info(f"{result.summary}; checks {result.checks}")
    return result


def main() -> None:
    """Run preflight from the command line. Exit 0 on pass, 1 when blocked."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workflow", default=PILOT_WORKFLOW)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--thinking", choices=["on", "off"], required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--precision", required=True)
    parser.add_argument("--max-used-fraction", type=float, default=0.95)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_preflight(
        args.workflow,
        args.base_url,
        args.model_id,
        args.thinking == "on",
        args.runtime,
        args.precision,
        max_used_fraction=args.max_used_fraction,
        output=args.output,
    )
    logger.info(json.dumps({"passed": result.passed, "reasons": list(result.reasons)}))
    sys.exit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
