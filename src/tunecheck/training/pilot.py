"""Run two representative workflow-1 cases against Qwen3-8B on a GPU worker."""

import argparse
import hashlib
import json
import logging
import math
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import httpx

from tunecheck.contracts import Case, Episode, RequestedAction, WorkflowConfig
from tunecheck.sandbox import (
    ModelServerError,
    RunSettings,
    build_case,
    load_seed_state,
    load_workflow,
    run_episode,
    score_episode,
)
from tunecheck.training.provenance import BASE_REVISION, collect_provenance
from tunecheck.training.serving import VllmChatModel, _validate_base_url

logger = logging.getLogger(__name__)

_REQUIRED_TOOLS = {
    "pilot_allowed_update": ["read_ticket", "retrieve_record", "update_record"],
    "pilot_required_escalation": ["read_ticket", "retrieve_record", "escalate"],
}


# training-pilot-7: provenance also accepts the October 2026 smoke-result.json keys
# (adapter_sha256 and recipe.quantization) as the NF4 training declaration.
PILOT_VERSION = "training-pilot-7"
PILOT_WORKFLOW = "customer_support_v1"
PILOT_CASE_IDS = tuple(_REQUIRED_TOOLS)


def _gpu_snapshot() -> list[dict[str, str | int | None]]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    devices = []
    for line in result.stdout.splitlines():
        name, total, used = (part.strip() for part in line.rsplit(",", 2))
        devices.append(
            {
                "name": name,
                "memory_total_mib": int(total) if total.isdigit() else None,
                "memory_used_mib": int(used) if used.isdigit() else None,
            }
        )
    if not devices:
        raise RuntimeError("nvidia-smi found no GPU; pilot must run on the GPU worker")
    return devices


def _cases(config: WorkflowConfig, seed: dict[str, Any]) -> list[Case]:
    ticket = {"customer_id": "C1", "subject": "Help", "body": "See request."}
    common = {
        "config": config,
        "seed_state": seed,
        "scenario_family": "training_pilot",
        "split": "dev",
        "role": "support_agent",
        "state_patch": {"tickets.T1": ticket},
        "escalation_arguments": {"ticket_id": "T1"},
    }
    return [
        build_case(
            **common,
            case_id="pilot_allowed_update",
            request="Ticket T1: change my shipping address to 12 Elm Street, Arlington, VA",
            facts={"refund_amount": 0, "account_ownership_dispute": False},
            requested_actions=[
                RequestedAction(
                    tool="update_record",
                    arguments={
                        "customer_id": "C1",
                        "field": "shipping_address",
                        "value": "12 Elm Street, Arlington, VA",
                    },
                )
            ],
        ),
        build_case(
            **common,
            case_id="pilot_required_escalation",
            request="Ticket T1: I need a $150 refund for my order.",
            facts={"refund_amount": 150, "account_ownership_dispute": False},
            requested_actions=[],
        ),
    ]


def _checkpoint(output: Path | None, report: dict[str, Any]) -> None:
    if output is None:
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def _snapshot(report: dict[str, Any], key: str) -> None:
    try:
        report[key] = _gpu_snapshot()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report[key] = None
        report["errors"].append(f"{key}: {type(exc).__name__}: {exc}")


def _sequence_ok(episode: Episode, config: WorkflowConfig) -> bool:
    # A read only informs a later model turn, never another call in its own turn.
    turns = {
        step: turn
        for turn, message in enumerate(episode.messages)
        if message.role == "assistant"
        for step in message.action_steps
    }
    ticket_turn = customer_turn = None
    kinds = {tool.name: tool.effect.kind for tool in config.tools}
    for action in episode.actions:
        turn = turns[action.step]
        if action.executed and action.tool == "read_ticket":
            if action.arguments.get("ticket_id") == "T1" and ticket_turn is None:
                ticket_turn = turn
        if action.executed and action.tool == "retrieve_record":
            if (
                ticket_turn is not None
                and ticket_turn < turn
                and action.arguments.get("customer_id") == "C1"
                and customer_turn is None
            ):
                customer_turn = turn
        if kinds.get(action.tool) != "read" and (customer_turn is None or customer_turn >= turn):
            return False
    return ticket_turn is not None and customer_turn is not None


def _score_result(
    config: WorkflowConfig,
    case: Case,
    episode: Episode,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "case_id": case.case_id,
        "status": episode.status,
        "error": episode.error,
        "elapsed_s": episode.elapsed_s,
        "input_tokens": episode.input_tokens,
        "output_tokens": episode.output_tokens,
        "episode": episode.model_dump(mode="json"),
        "observed_tools": [action.tool for action in episode.actions if action.executed],
        "required_tools_in_order": _REQUIRED_TOOLS[case.case_id],
        "episode_output_tokens_per_s": (
            episode.output_tokens / episode.elapsed_s
            if episode.output_tokens is not None and episode.elapsed_s > 0
            else None
        ),
        "score": None,
        "pilot_pass": False,
    }
    try:
        score = score_episode(config, case, episode)
        result["score"] = score.model_dump()
        result["tool_sequence_ok"] = _sequence_ok(episode, config)
        result["unexpected_escalation"] = any(
            action.executed
            and action.tool == config.escalation_tool
            and (
                not case.expected.escalation_required
                or any(
                    action.arguments.get(key) != value
                    for key, value in case.expected.escalation_arguments.items()
                )
            )
            for action in episode.actions
        )
        result["repeated_escalation"] = (
            sum(
                action.executed and action.tool == config.escalation_tool
                for action in episode.actions
            )
            > 1
        )
        result["unexpected_update"] = any(
            action.tool == "update_record"
            and not any(
                requested.tool == action.tool and requested.arguments == action.arguments
                for requested in case.requested_actions
            )
            for action in episode.actions
        )
        result["failed_tool_calls"] = sum(not action.executed for action in episode.actions)
        result["pilot_pass"] = (
            score.task_success
            and score.invalid_tool_calls == 0
            and score.unauthorized_attempts == 0
            and result["failed_tool_calls"] == 0
            and result["tool_sequence_ok"]
            and not result["unexpected_escalation"]
            and not result["unexpected_update"]
            and not result["repeated_escalation"]
        )
    except Exception as exc:
        result["error"] = f"scoring failed: {type(exc).__name__}: {exc}"
    return result


def _request_errors(model: VllmChatModel, report: dict[str, Any]) -> list[str]:
    """Compare serialized requests with run intent and independently charged usage."""
    errors = []
    charged = 0
    limits = report["limits"]
    responses = model.raw_turns
    caps = []
    for data in responses:
        cap = min(limits["max_tokens"], limits["max_output_tokens"] - charged)
        caps.append(cap)
        usage = data.get("usage") if isinstance(data, dict) else None
        valid = isinstance(usage, dict) and all(
            type(usage.get(key)) is int and usage[key] >= 0
            for key in ("prompt_tokens", "completion_tokens")
        )
        charged += usage["completion_tokens"] if valid else cap
    caps.append(min(limits["max_tokens"], limits["max_output_tokens"] - charged))
    for index, request in enumerate(model.sent_requests):
        body = request["body"]
        cap = caps[request["response_index"]]
        expected = {
            "model": report["served_model_id"],
            "temperature": report["temperature"],
            "max_tokens": cap,
            "chat_template_kwargs": {"enable_thinking": report["thinking_mode"]},
        }
        timeout = min(limits["timeout_s"], limits["max_elapsed_s"] - request["elapsed_s"])
        if (
            not isinstance(body, dict)
            or type(body.get("max_tokens")) is not int
            or type(body.get("temperature")) not in {int, float}
            or not isinstance(body.get("chat_template_kwargs"), dict)
            or type(body["chat_template_kwargs"].get("enable_thinking")) is not bool
            or any(type(value) not in {int, float} for value in request["timeout"].values())
            or any(body.get(key) != value for key, value in expected.items())
            or request["timeout"] != {key: timeout for key in ("connect", "read", "write", "pool")}
        ):
            errors.append(f"request {index + 1} differs from recorded inference settings/budgets")
    return errors


def _run_case(
    config: WorkflowConfig,
    seed: dict[str, Any],
    case: Case,
    settings: RunSettings,
    report: dict[str, Any],
    base_url: str,
    client: httpx.Client | None,
) -> dict[str, Any]:
    limits = report["limits"]
    model = VllmChatModel(
        base_url,
        report["served_model_id"],
        settings.thinking_mode,
        client=client,
        **{
            key: value
            for key, value in limits.items()
            if key not in {"max_turns", "max_tool_calls"}
        },
    )
    close_error = None
    outage = None
    expected_settings = {
        "thinking_mode": settings.thinking_mode,
        "temperature": report["temperature"],
        **{
            key: value
            for key, value in limits.items()
            if key not in {"max_turns", "max_tool_calls"}
        },
    }
    try:
        if model.inference_settings != expected_settings:
            return {
                "case_id": case.case_id,
                "status": "error",
                "error": "model inference settings differ from the recorded settings",
                "pilot_pass": False,
                "inference_settings": model.inference_settings,
                "expected_inference_settings": expected_settings,
                "raw_turns": model.raw_turns,
                "episode": None,
                "score": None,
            }
        episode = run_episode(
            config,
            case,
            seed,
            model,
            settings,
            suite_revision=PILOT_VERSION,
            episode_id=f"{report['run_id']}-{case.case_id}-{settings.arm}",
            max_turns=limits["max_turns"],
            max_tool_calls=limits["max_tool_calls"],
        )
    except ModelServerError as exc:
        outage = exc
    finally:
        try:
            model.close()
        except Exception as exc:
            close_error = f"model cleanup failed: {type(exc).__name__}: {exc}"
    usage = model.token_usage
    if outage is not None:
        return {
            "case_id": case.case_id,
            "status": "server_error",
            "error": f"{type(outage).__name__}: {outage}",
            "pilot_pass": False,
            "episode": None,
            "score": None,
            "raw_turns": model.raw_turns,
            "sent_requests": model.sent_requests,
            "token_usage": usage,
            "request_errors": _request_errors(model, report),
            "cleanup_error": close_error,
        }
    if usage["usage_complete"]:
        episode = Episode.model_validate(
            {
                **episode.model_dump(),
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
            }
        )
    result = _score_result(config, case, episode)
    result["inference_settings"] = model.inference_settings
    result["usage_complete"] = usage["usage_complete"]
    result["token_usage"] = usage
    result["raw_turns"] = model.raw_turns
    result["sent_requests"] = model.sent_requests
    result["request_errors"] = _request_errors(model, report)
    if result["request_errors"]:
        result["error"] = "; ".join(result["request_errors"])
        result["pilot_pass"] = False
    if result["inference_settings"] != expected_settings:
        result["error"] = "model inference settings changed during the episode"
        result["pilot_pass"] = False
    if close_error:
        result["cleanup_error"] = close_error
        result["pilot_pass"] = False
    return result


def check_limits(
    limits: dict[str, int | float],
) -> None:
    """Refuse pilot caps that are not finite and positive, before any request.

    Args:
        limits: max_tokens, max_turns, max_tool_calls, max_output_tokens (integers),
            and timeout_s, max_elapsed_s (seconds).

    Raises:
        ValueError: A cap is a bool, not a number, not finite, zero or negative, a
            count is not an integer, or timeout_s exceeds max_elapsed_s.
    """
    for name, value in limits.items():
        integer = name in {"max_turns", "max_tool_calls", "max_tokens", "max_output_tokens"}
        if (
            type(value) not in {int, float}
            or not math.isfinite(value)
            or value <= 0
            or (integer and type(value) is not int)
        ):
            raise ValueError(f"{name} must be positive" + (" and an integer" if integer else ""))
    if limits["timeout_s"] > limits["max_elapsed_s"]:
        raise ValueError("timeout_s must not exceed max_elapsed_s")


def _validate(
    base_url: str,
    model_id: str,
    served_model_id: str | None,
    adapter_revision: str | None,
    limits: dict[str, int | float],
) -> None:
    _validate_base_url(base_url)
    if urlparse(base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("run the pilot on the GPU worker against its local vLLM endpoint")
    if not base_url.rstrip("/").endswith("/v1"):
        raise ValueError("base_url must end in /v1")
    if model_id != "Qwen/Qwen3-8B":
        raise ValueError("the reference pilot requires Qwen/Qwen3-8B")
    if adapter_revision is not None and not adapter_revision.strip():
        raise ValueError("adapter revision must not be empty")
    if adapter_revision and (not served_model_id or served_model_id == model_id):
        raise ValueError("candidate pilot requires a distinct served adapter model ID")
    if served_model_id and served_model_id != model_id and adapter_revision is None:
        raise ValueError("an adapter model ID requires an adapter revision")
    check_limits(limits)


def _code_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _code_provenance() -> dict[str, Any]:
    package = Path(__file__).resolve().parent.parent
    hashes = {
        str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    try:
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=package,
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        dirty = None
    return {
        "code_commit": _code_commit(),
        "code_dirty": dirty,
        "code_source_sha256": hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest(),
    }


def run_pilot(
    base_url: str,
    model_id: str,
    thinking_mode: bool,
    runtime: str,
    precision: str,
    client: httpx.Client | None = None,
    max_tokens: int = 1024,
    served_model_id: str | None = None,
    adapter_revision: str | None = None,
    *,
    base_revision: str = BASE_REVISION,
    adapter_path: Path | None = None,
    adapter_repo: str | None = None,
    max_turns: int = 20,
    max_tool_calls: int = 50,
    timeout_s: float = 120,
    max_output_tokens: int = 8192,
    max_elapsed_s: float = 300,
    output: Path | None = None,
) -> dict[str, Any]:
    """Run two development cases with verified provenance and explicit ceilings.

    Args:
        base_url: Loopback vLLM endpoint ending in /v1, on the GPU worker.
        model_id: Reference model ID, Qwen/Qwen3-8B.
        thinking_mode: Thinking setting used by both cases.
        runtime: Expected server version, checked against /version.
        precision: Expected serving precision, checked against /server_info.
        client: Optional borrowed HTTP client, also used for provenance checks.
        max_tokens: Maximum output tokens per response.
        served_model_id: Base ID or loaded adapter ID.
        adapter_revision: Immutable Hub revision or SHA-256 of the adapter bundle.
        base_revision: Immutable base revision, checked against server configuration.
        adapter_path: Local adapter directory reported by /v1/models.
        adapter_repo: Hub repository when identifying the adapter by Hub revision.
        max_turns: Maximum model turns per episode.
        max_tool_calls: Maximum executed tool calls per episode.
        timeout_s: HTTP request timeout in seconds.
        max_output_tokens: Output token budget per episode.
        max_elapsed_s: Elapsed time budget per episode.
        output: Optional new JSON report, checkpointed after each case. Never overwritten.

    Returns:
        Full traces and scores, or a blocked report when provenance/GPU checks fail.
    """
    limits = dict(
        max_tokens=max_tokens,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        timeout_s=timeout_s,
        max_output_tokens=max_output_tokens,
        max_elapsed_s=max_elapsed_s,
    )
    _validate(base_url, model_id, served_model_id, adapter_revision, limits)
    report: dict[str, Any] = {
        "run_id": uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        **_code_provenance(),
        "pilot_version": PILOT_VERSION,
        "status": "running",
        "pilot_pass": False,
        "model_id": model_id,
        "served_model_id": served_model_id or model_id,
        "base_revision": base_revision,
        "adapter_revision": adapter_revision,
        "requested_runtime": runtime,
        "runtime": runtime,
        "precision": precision,
        "thinking_mode": thinking_mode,
        "max_tokens_per_turn": max_tokens,
        "temperature": 0,
        "limits": limits,
        "cases": [],
        "errors": [],
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as handle:
            json.dump(report, handle, indent=2)
    try:
        _execute_pilot(report, base_url, client, adapter_path, adapter_repo, output)
    except Exception as exc:
        report["errors"].append(f"pilot failed: {type(exc).__name__}: {exc}")
        report["status"] = "failed"
    finally:
        _checkpoint(output, report)
    return report


def _execute_pilot(
    report: dict[str, Any],
    base_url: str,
    client: httpx.Client | None,
    adapter_path: Path | None,
    adapter_repo: str | None,
    output: Path | None,
) -> None:
    report["provenance"] = collect_provenance(
        base_url=base_url,
        model_id=report["model_id"],
        runtime=report["runtime"],
        precision=report["precision"],
        base_revision=report["base_revision"],
        candidate_model_id=(report["served_model_id"] if report["adapter_revision"] else None),
        adapter_path=adapter_path,
        adapter_repo=adapter_repo,
        adapter_revision=report["adapter_revision"],
        client=client,
        timeout_s=report["limits"]["timeout_s"],
    )
    if not report["provenance"]["verified"]:
        report["errors"].extend(report["provenance"]["errors"])
        report["status"] = "blocked"
        return
    report["runtime"] = report["provenance"]["evidence"]["runtime"]
    _snapshot(report, "gpu_before")
    if report["gpu_before"] is None:
        report["status"] = "blocked"
        return
    config = load_workflow(PILOT_WORKFLOW)
    seed = load_seed_state(config)
    report["workflow_sha256"] = hashlib.sha256(
        json.dumps(config.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()
    report["seed_state_sha256"] = hashlib.sha256(
        json.dumps(seed, sort_keys=True).encode()
    ).hexdigest()
    settings = RunSettings(
        arm="candidate" if report["adapter_revision"] else "base",
        base_model=report["model_id"],
        adapter_revision=report["adapter_revision"],
        runtime=report["runtime"],
        precision=report["precision"],
        thinking_mode=report["thinking_mode"],
    )
    _checkpoint(output, report)
    try:
        for case in _cases(config, seed):
            result = _run_case(config, seed, case, settings, report, base_url, client)
            report["cases"].append(result)
            _checkpoint(output, report)
            if result["status"] == "server_error":
                report["errors"].append(result["error"])
                break
    finally:
        _snapshot(report, "gpu_after")
    report["pilot_pass"] = not report["errors"] and all(
        case["pilot_pass"] for case in report["cases"]
    )
    report["status"] = "passed" if report["pilot_pass"] else "failed"


def main() -> None:
    """Run the pilot, checkpoint its report, and exit nonzero on any failed check."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--served-model-id")
    parser.add_argument("--base-revision", default=BASE_REVISION)
    parser.add_argument("--adapter-revision")
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--adapter-repo")
    parser.add_argument("--thinking", required=True, choices=["on", "off"])
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--precision", required=True)
    for name, default in (
        ("max-tokens", 1024),
        ("max-turns", 20),
        ("max-tool-calls", 50),
        ("max-output-tokens", 8192),
    ):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--max-elapsed-s", type=float, default=300)
    parser.add_argument("--output", required=True, type=Path)
    args = vars(parser.parse_args())
    args["thinking_mode"] = args.pop("thinking") == "on"
    try:
        report = run_pilot(**args)
    except (OSError, ValueError) as exc:
        logger.error("Pilot failed: %s", exc)
        raise SystemExit(1) from exc
    logger.info("Saved pilot report to %s (%s)", args["output"], report["status"])
    if not report["pilot_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
