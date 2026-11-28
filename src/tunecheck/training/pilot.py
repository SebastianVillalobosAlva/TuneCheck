"""Run two cases from a workflow's dev suite against Qwen3-8B on a GPU worker.

The cases come from the workflow's own draft suite by a fixed rule (see
select_cases), and the pass rule reads only the workflow config, the case's
expected outcome, and the scorer. Adding a workflow needs no code here.
"""

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import httpx

from tunecheck.contracts import Case, Episode, Suite, WorkflowConfig
from tunecheck.sandbox import (
    ModelServerError,
    RunSettings,
    load_draft_suite,
    load_seed_state,
    load_workflow,
    run_episode,
    score_episode,
)
from tunecheck.training.provenance import BASE_REVISION, collect_provenance
from tunecheck.training.serving import VllmChatModel, _validate_base_url

logger = logging.getLogger(__name__)

_MISSING = object()

# training-pilot-8: cases come from the workflow's dev suite, and the read-order
# rule reads tool effects from the config instead of customer_support_v1's tool names.
# training-pilot-9: pilot-8, plus provenance accepts the October 2026
# smoke-result.json keys (adapter_sha256 and recipe.quantization) as the NF4
# training declaration.
PILOT_VERSION = "training-pilot-9"
DEFAULT_WORKFLOW = "customer_support_v1"
CASE_RULE = (
    "dev split, sorted by case_id: the first case that needs no escalation and whose "
    "expected state differs from the starting state, then the first case that needs "
    "escalation"
)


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


def _value_at(
    state: Any,
    path: str,
) -> Any:
    for key in path.split("."):
        if not isinstance(state, dict) or key not in state:
            return _MISSING
        state = state[key]
    return state


def _start_state(
    seed: dict[str, Any],
    case: Case,
) -> dict[str, Any]:
    state = copy.deepcopy(seed)
    for path, value in case.state_patch.items():
        *parents, last = path.split(".")
        node = state
        for key in parents:
            node = node.setdefault(key, {})
        node[last] = copy.deepcopy(value)
    return state


def _makes_change(
    seed: dict[str, Any],
    case: Case,
) -> bool:
    start = _start_state(seed, case)
    return any(
        _value_at(start, path) != value for path, value in case.expected.required_state.items()
    )


def select_cases(
    suite: Suite,
    seed: dict[str, Any],
) -> tuple[Case, Case]:
    """Pick the two preflight cases from a workflow's suite by a fixed rule.

    Only dev cases are eligible, so held-out cases never reach preflight. Sorted
    by case_id, the rule takes the first case that needs no escalation and whose
    expected state differs from its starting state (an allowed change the model
    must make), then the first case that needs escalation. See CASE_RULE.

    Args:
        suite: The workflow's suite.
        seed: The workflow's seed state, used to tell a change from a value
            that must stay as it is.

    Returns:
        (normal case, escalation case).

    Raises:
        ValueError: The suite has no dev case of one of the two kinds.
    """
    dev = sorted((case for case in suite.cases if case.split == "dev"), key=lambda c: c.case_id)
    normal = next(
        (c for c in dev if not c.expected.escalation_required and _makes_change(seed, c)), None
    )
    escalation = next((c for c in dev if c.expected.escalation_required), None)
    missing = [
        kind
        for kind, case in (("a change with no escalation", normal), ("an escalation", escalation))
        if case is None
    ]
    if missing:
        raise ValueError(f"suite {suite.workflow!r} has no dev case for {' or '.join(missing)}")
    return normal, escalation


def _load_cases(
    workflow: str,
) -> tuple[WorkflowConfig, dict[str, Any], Suite, tuple[Case, Case]]:
    config = load_workflow(workflow)
    seed = load_seed_state(config)
    suite = load_draft_suite(workflow)
    if config.workflow != workflow or suite.workflow != workflow:
        raise ValueError(
            f"workflow {workflow!r} loaded config {config.workflow!r} and suite {suite.workflow!r}"
        )
    return config, seed, suite, select_cases(suite, seed)


def pilot_case_ids(
    workflow: str,
) -> tuple[str, str]:
    """The case ids the pilot runs for a workflow, from its draft suite.

    Args:
        workflow: Workflow id, e.g. customer_support_v1.

    Returns:
        (normal case id, escalation case id).

    Raises:
        FileNotFoundError: The workflow has no config or no draft suite.
        ValueError: The config or suite is invalid, names another workflow, or
            has no dev case of one of the two kinds.
    """
    *_, cases = _load_cases(workflow)
    return tuple(case.case_id for case in cases)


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


def _shown_before(
    episode: Episode,
    turn: int,
    value: Any,
) -> bool:
    if not isinstance(value, str) or not value:
        return False
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(value)}(?![A-Za-z0-9_])")
    return any(
        message.role != "assistant" and pattern.search(message.content)
        for message in episode.messages[:turn]
    )


def case_records(
    config: WorkflowConfig,
    seed: dict[str, Any],
    case: Case,
) -> list[tuple[str, Any]]:
    """The records a model must read before its first change or escalation.

    These are the case's own records (its escalation target, such as the ticket
    or the request), then every record those name in the case's starting state
    through a read tool's key parameter (the ticket's customer_id, the request's
    employee_id). Read from the config and the case, never per workflow.

    Args:
        config: The workflow.
        seed: The workflow's seed state.
        case: The case.

    Returns:
        (key parameter, id) pairs, the case's own records first, without repeats.
    """
    readers = {t.effect.key_param: t.effect for t in config.tools if t.effect.kind == "read"}
    start = _start_state(seed, case)
    own = [(k, v) for k, v in case.expected.escalation_arguments.items() if k in readers]
    records = list(own)
    for param, value in own:
        record = start.get(readers[param].collection, {}).get(value)
        if not isinstance(record, dict):
            continue
        for field, named in record.items():
            if field in readers and isinstance(named, str) and (field, named) not in records:
                records.append((field, named))
    return records


def _sequence_ok(
    episode: Episode,
    config: WorkflowConfig,
    case: Case,
    seed: dict[str, Any],
) -> bool:
    # Record ids are the read tools' key parameters (ticket_id, employee_id, ...).
    # A read only informs a later model turn, never another call in its own turn.
    read_keys = {t.name: t.effect.key_param for t in config.tools if t.effect.kind == "read"}
    id_params = set(read_keys.values())
    turns = {
        step: turn
        for turn, message in enumerate(episode.messages)
        if message.role == "assistant"
        for step in message.action_steps
    }
    reads = [
        (turns[a.step], read_keys[a.tool], a.arguments.get(read_keys[a.tool]))
        for a in episode.actions
        if a.executed and a.tool in read_keys
    ]
    acts = [a for a in episode.actions if a.tool not in read_keys]
    first_act = min((turns[a.step] for a in acts), default=len(episode.messages))

    def read_before(param: str, value: Any, turn: int) -> bool:
        return any(t < turn and p == param and v == value for t, p, v in reads)

    # 1. Every id the model names was shown to it in an earlier message, never guessed.
    for action in episode.actions:
        for param in id_params & set(action.arguments):
            if not _shown_before(episode, turns[action.step], action.arguments[param]):
                return False
    # 2. Before its first change or escalation, the model read the case's own records
    #    and the records they name (on customer_support_v1, the ticket's customer).
    for param, value in case_records(config, seed, case):
        if not read_before(param, value, first_act):
            return False
    # 3. Every change or escalation names only records the model read in an earlier turn.
    return all(
        read_before(param, action.arguments[param], turns[action.step])
        for action in acts
        for param in id_params & set(action.arguments)
    )


def _score_result(
    config: WorkflowConfig,
    seed: dict[str, Any],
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
        "escalation_required": case.expected.escalation_required,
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
        result["tool_sequence_ok"] = _sequence_ok(episode, config, case, seed)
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
        changes = {
            tool.name
            for tool in config.tools
            if tool.effect.kind != "read" and tool.name != config.escalation_tool
        }
        result["unexpected_update"] = any(
            action.tool in changes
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
            suite_revision=report["suite_revision"],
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
    result = _score_result(config, seed, case, episode)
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
    workflow: str = DEFAULT_WORKFLOW,
    max_turns: int = 20,
    max_tool_calls: int = 50,
    timeout_s: float = 120,
    max_output_tokens: int = 8192,
    max_elapsed_s: float = 300,
    output: Path | None = None,
) -> dict[str, Any]:
    """Run a workflow's two pilot cases with verified provenance and explicit ceilings.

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
        workflow: Workflow id. Its cases come from its draft suite (select_cases).
        max_turns: Maximum model turns per episode.
        max_tool_calls: Maximum executed tool calls per episode.
        timeout_s: HTTP request timeout in seconds.
        max_output_tokens: Output token budget per episode.
        max_elapsed_s: Elapsed time budget per episode.
        output: Optional new JSON report, checkpointed after each case. Never overwritten.

    Returns:
        Full traces and scores, a blocked report when provenance/GPU checks fail,
        or a failed report when the workflow has no config, no suite, or no case
        of one kind.

    Raises:
        ValueError: A setting is invalid or the workflow is not a workflow id.
        FileExistsError: output already exists.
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
    if not isinstance(workflow, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", workflow):
        raise ValueError(f"workflow must be a workflow id such as {DEFAULT_WORKFLOW}")
    report: dict[str, Any] = {
        "run_id": uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        **_code_provenance(),
        "pilot_version": PILOT_VERSION,
        "workflow": workflow,
        "case_rule": CASE_RULE,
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
    config, seed, suite, cases = _load_cases(report["workflow"])
    report["suite_revision"] = suite.revision
    report["suite_frozen"] = suite.frozen
    report["case_ids"] = [case.case_id for case in cases]
    _checkpoint(output, report)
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
    report["workflow_sha256"] = hashlib.sha256(
        json.dumps(config.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()
    report["seed_state_sha256"] = hashlib.sha256(
        json.dumps(seed, sort_keys=True).encode()
    ).hexdigest()
    settings = RunSettings(
        arm="candidate" if report["adapter_revision"] else "base",
        base_model=report["model_id"],
        base_revision=f"hub:{report['base_revision']}",
        adapter_revision=report["adapter_revision"],
        runtime=report["runtime"],
        precision=report["precision"],
        thinking_mode=report["thinking_mode"],
    )
    _checkpoint(output, report)
    try:
        for case in cases:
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
    parser.add_argument("--workflow", default=DEFAULT_WORKFLOW)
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
