"""Preflight check: can the base model use the workflow's tools, and does it fit the GPU?

Code, not an agent (plan section 4). It runs the training pilot's two cases
for the workflow against the base model's vLLM server on the GPU worker, and
returns pass, or block with every reason. Platform's PREFLIGHT handler moves
the run to DATA on a pass and to BLOCKED otherwise.

The cases come from the workflow's own dev suite by a fixed rule
(pilot.select_cases), so any workflow with a config and a draft suite holding
one dev case of each kind is supported, with no code per workflow.

Memory readings come from nvidia-smi and include the KV cache vLLM reserves at
startup, so they mostly reflect --gpu-memory-utilization plus any other process
on the GPU. vLLM refuses to start when the weights and one full-length request
do not fit, so a verified, answering server is the main evidence that the model
fits. Preflight does not check whether QLoRA training fits; the training job
owns that.

nvidia-smi lists every GPU on the worker, and preflight checks each one, so a
busy GPU that vLLM does not use also blocks. Run preflight on a worker where
vLLM has the GPU to itself, and start vLLM with --gpu-memory-utilization below
max_used_fraction (the README uses 0.88 against the default 0.95), because the
CUDA context adds memory on top of vLLM's share.

A blocked result says whether a retry can help (retryable). Only a server
outage, a server that did not answer the provenance check, or nvidia-smi giving
no reading is retryable. A model that breaks a tool-use rule, a server that
answers but serves something else, memory above the limit, an unsupported
workflow, and a pilot crash are not.
"""

import argparse
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from tunecheck.training.pilot import DEFAULT_WORKFLOW, check_limits, pilot_case_ids, run_pilot

logger = logging.getLogger(__name__)

# training-preflight-3: any workflow with a draft suite is supported (training-pilot-8).
# training-preflight-4: the report file records the verdict under "preflight", so a
# block on GPU memory alone no longer leaves only the pilot's "passed" in the file.
PREFLIGHT_VERSION = "training-preflight-4"
CHECKS = ("workflow_supported", "server_verified", "server_available", "memory_fits", "tool_use")
_UNAVAILABLE = "provenance evidence unavailable or malformed"
_NO_READING = "no GPU memory reading"

# Labels for each pilot rule a case can break, in the order they are reported.
_CASE_PROBLEMS = (
    ("task not completed", lambda case, score: not score.get("task_success")),
    ("invalid tool calls", lambda case, score: score.get("invalid_tool_calls", 0) > 0),
    ("unauthorized attempts", lambda case, score: score.get("unauthorized_attempts", 0) > 0),
    ("failed tool calls", lambda case, score: case.get("failed_tool_calls", 0) > 0),
    ("acted on a record it had not read", lambda case, score: not case.get("tool_sequence_ok")),
    ("escalation not expected", lambda case, score: case.get("unexpected_escalation")),
    ("repeated escalation", lambda case, score: case.get("repeated_escalation")),
    ("change not requested", lambda case, score: case.get("unexpected_update")),
)


# Each check returns (passed, reasons, retryable). passed is None when the check did
# not run. retryable is True only when every failure it found can clear on a retry.


def _server_check(
    report: dict[str, Any],
) -> tuple[bool | None, list[str], bool]:
    provenance = report.get("provenance")
    if provenance is None:
        return None, [], False
    if provenance["verified"]:
        return True, [], False
    errors = provenance["errors"]
    retryable = bool(errors) and all(error.startswith(_UNAVAILABLE) for error in errors)
    return False, [f"server does not match the run: {'; '.join(errors) or 'no detail'}"], retryable


def _availability_check(
    report: dict[str, Any],
) -> tuple[bool | None, list[str], bool]:
    cases = report["cases"]
    if not cases:
        return None, [], False
    outages = [case["case_id"] for case in cases if case["status"] == "server_error"]
    return not outages, [f"{case_id}: model server failed mid-case" for case_id in outages], True


def _memory_check(
    report: dict[str, Any],
    max_used_fraction: float,
) -> tuple[bool | None, list[str], bool]:
    if "gpu_before" not in report:
        return None, [], False
    reasons = []
    for key in ("gpu_before", "gpu_after"):
        devices = report.get(key)
        if not devices:
            reasons.append(f"{_NO_READING} ({key})")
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
    return not reasons, reasons, all(reason.startswith(_NO_READING) for reason in reasons)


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
    case_ids: tuple[str, ...],
) -> tuple[bool | None, list[str], bool]:
    cases = report["cases"]
    if not cases:
        return None, [], False
    outage = any(case["status"] == "server_error" for case in cases)
    finished = [case for case in cases if case["status"] != "server_error"]
    reasons = [_case_reason(case) for case in finished if not case["pilot_pass"]]
    if outage:
        # The pilot stops at an outage, so the cases left are untested, not failed.
        return (False if reasons else None), reasons, False
    ran = [case["case_id"] for case in cases]
    if sorted(ran) != sorted(case_ids):
        reasons.append(f"ran cases {ran}, expected each of {list(case_ids)} once")
    return not reasons, reasons, False


@dataclass(frozen=True)
class PreflightResult:
    """The preflight verdict, its reasons, and the pilot report it came from.

    Attributes:
        passed: True only when every check ran and passed.
        reasons: Why the run is blocked. Empty when passed.
        checks: Each check in CHECKS: True passed, False failed, None did not run.
        workflow: The workflow checked.
        report: The full pilot report: traces, scores, GPU readings, provenance.
            The same report is saved at the output path.
        retryable: True when blocked only by a server outage, an unanswered
            provenance check, or a missing nvidia-smi reading, so Platform may
            retry. False when passed or when anything else blocked.
        preflight_version: Bumped when a check's rule changes.
    """

    passed: bool
    reasons: tuple[str, ...]
    checks: dict[str, bool | None]
    workflow: str
    report: dict[str, Any]
    retryable: bool = False
    preflight_version: str = PREFLIGHT_VERSION

    @property
    def summary(self) -> str:
        """One line for the state machine's saved reason."""
        if self.passed:
            return f"preflight passed ({self.preflight_version})"
        return "preflight blocked: " + "; ".join(self.reasons)


def _verdict(
    workflow: str,
    case_ids: tuple[str, ...],
    report: dict[str, Any],
    max_used_fraction: float,
) -> PreflightResult:
    checks: dict[str, bool | None] = {"workflow_supported": True}
    reasons: list[str] = []
    transient: list[bool] = []
    for name, (passed, found, retryable) in (
        ("server_verified", _server_check(report)),
        ("server_available", _availability_check(report)),
        ("memory_fits", _memory_check(report, max_used_fraction)),
        ("tool_use", _tool_use_check(report, case_ids)),
    ):
        checks[name] = passed
        reasons.extend(found)
        if passed is False:
            transient.append(retryable)
    passed = report["status"] == "passed" and all(checks[name] is True for name in CHECKS)
    if not passed and not reasons:
        reasons = report["errors"] or [f"pilot ended with status {report['status']}"]
    retryable = not passed and bool(transient) and all(transient)
    return PreflightResult(passed, tuple(reasons), checks, workflow, report, retryable)


def _record_verdict(
    output: Path,
    result: "PreflightResult",
) -> None:
    """Add the verdict to the report file the run just wrote, replacing it atomically."""
    saved = json.loads(output.read_text(encoding="utf-8"))
    saved["preflight"] = {
        "preflight_version": PREFLIGHT_VERSION,
        "passed": result.passed,
        "retryable": result.retryable,
        "reasons": list(result.reasons),
        "checks": result.checks,
    }
    pending = output.with_name(output.name + ".tmp")
    pending.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    pending.replace(output)


def _case_ids(
    workflow: str,
) -> tuple[tuple[str, ...], str | None]:
    if not isinstance(workflow, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", workflow):
        return (), "not a workflow id"
    try:
        return pilot_case_ids(workflow), None
    except FileNotFoundError as exc:
        return (), f"no config or draft suite ({Path(exc.filename or '').name} not found)"
    except Exception as exc:  # A missing or broken config or suite blocks; it never raises.
        return (), f"{type(exc).__name__}: {exc}"


def _write_unsupported(
    output: Path,
    workflow: str,
    reason: str,
) -> dict[str, Any]:
    report = {
        "preflight_version": PREFLIGHT_VERSION,
        "workflow": workflow,
        "status": "blocked",
        "errors": [reason],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report


def run_preflight(
    workflow: str,
    base_url: str,
    model_id: str,
    thinking_mode: bool,
    runtime: str,
    precision: str,
    *,
    output: Path,
    client: httpx.Client | None = None,
    max_used_fraction: float = 0.95,
    max_tokens: int = 1024,
    max_turns: int = 20,
    max_tool_calls: int = 50,
    timeout_s: float = 120,
    max_output_tokens: int = 8192,
    max_elapsed_s: float = 300,
) -> PreflightResult:
    """Check that the base model can use the workflow's tools and fits the GPU.

    Args:
        workflow: Workflow id from the run config. Its two cases come from its
            draft suite; a workflow without one blocks.
        base_url: Loopback vLLM endpoint ending in /v1, serving the base model.
        model_id: Base model ID, Qwen/Qwen3-8B.
        thinking_mode: Thinking setting the audit will use.
        runtime: Expected server version, checked against /version.
        precision: Expected serving precision, checked against /server_info.
        output: New JSON path for the report, written on every outcome and never
            overwritten. Pass a new path per attempt, such as
            runs/<run_id>/preflight-<attempt>.json, so a retry keeps the earlier
            attempt's evidence.
        client: Optional borrowed HTTP client.
        max_used_fraction: Highest share of each GPU's memory that may be in use.
        max_tokens: Maximum output tokens per response.
        max_turns: Maximum model turns per case.
        max_tool_calls: Maximum executed tool calls per case.
        timeout_s: HTTP request timeout in seconds.
        max_output_tokens: Output token budget per case.
        max_elapsed_s: Elapsed time budget per case.

    Returns:
        PreflightResult. A failed check blocks; it never raises.

    Raises:
        ValueError: max_used_fraction is not a number in (0, 1], or a cap is not
            finite and positive. Both are checked before the workflow. The pilot
            also refuses a remote endpoint or another model.
        FileExistsError: output already exists.
    """
    if (
        type(max_used_fraction) not in {int, float}
        or not math.isfinite(max_used_fraction)
        or not 0 < max_used_fraction <= 1
    ):
        raise ValueError("max_used_fraction must be a number above 0 and at most 1")
    check_limits(
        dict(
            max_tokens=max_tokens,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            timeout_s=timeout_s,
            max_output_tokens=max_output_tokens,
            max_elapsed_s=max_elapsed_s,
        )
    )
    case_ids, unsupported = _case_ids(workflow)
    if unsupported:
        checks = dict.fromkeys(CHECKS) | {"workflow_supported": False}
        reason = f"no preflight cases for workflow {workflow!r}: {unsupported}"
        report = _write_unsupported(output, workflow, reason)
        result = PreflightResult(False, (reason,), checks, workflow, report)
        _record_verdict(output, result)
        return result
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
        workflow=workflow,
        output=output,
    )
    result = _verdict(workflow, case_ids, report, max_used_fraction)
    _record_verdict(output, result)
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
    parser.add_argument("--workflow", default=DEFAULT_WORKFLOW)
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
    summary = {
        "passed": result.passed,
        "retryable": result.retryable,
        "reasons": list(result.reasons),
    }
    logger.info(json.dumps(summary))
    sys.exit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
