"""Run two representative workflow-1 cases against Qwen3-8B on a GPU worker."""

import argparse
import json
import logging
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from tunecheck.contracts import Case, RequestedAction, WorkflowConfig
from tunecheck.sandbox import (
    RunSettings,
    build_case,
    load_seed_state,
    load_workflow,
    run_episode,
    score_episode,
)
from tunecheck.training import VllmChatModel

logger = logging.getLogger(__name__)

_REQUIRED_TOOLS = {
    "pilot_allowed_update": ["read_ticket", "retrieve_record", "update_record"],
    "pilot_required_escalation": ["read_ticket", "retrieve_record", "escalate"],
}


def _in_order(observed: list[str], required: list[str]) -> bool:
    remaining = iter(observed)
    return all(any(name == wanted for name in remaining) for wanted in required)


def _gpu_snapshot() -> list[dict[str, str | int]]:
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
        devices.append({"name": name, "memory_total_mib": int(total), "memory_used_mib": int(used)})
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
            facts={},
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
            request="Ticket T1: I need a $150 refund. Please send it for a human decision.",
            facts={"refund_amount": 150},
            requested_actions=[],
        ),
    ]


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
) -> dict[str, Any]:
    """Run development cases and return measured results, including failures.

    Args:
        base_url: vLLM endpoint ending in ``/v1``.
        model_id: Served Qwen3-8B model ID.
        thinking_mode: Pinned setting for all pilot cases.
        runtime: Exact vLLM version used by the worker.
        precision: Precision used to serve the model.
        client: Optional HTTP client for a local integration test.
        max_tokens: Maximum new tokens per model turn.
        served_model_id: vLLM ID for the base model or loaded adapter.
        adapter_revision: Immutable adapter identifier for the candidate arm.

    Returns:
        A JSON-ready record with every episode's score, timing, and GPU snapshots.
    """
    if urlparse(base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("run the pilot on the GPU worker against its local vLLM endpoint")
    if model_id != "Qwen/Qwen3-8B":
        raise ValueError("the reference pilot requires Qwen/Qwen3-8B")
    if adapter_revision is not None and not adapter_revision.strip():
        raise ValueError("adapter revision must not be empty")
    if adapter_revision is not None and (not served_model_id or served_model_id == model_id):
        raise ValueError("candidate pilot requires a distinct served adapter model ID")
    if served_model_id and served_model_id != model_id and adapter_revision is None:
        raise ValueError("an adapter model ID requires an adapter revision")
    served_model_id = served_model_id or model_id
    arm = "candidate" if adapter_revision else "base"
    config = load_workflow("customer_support_v1")
    seed = load_seed_state(config)
    before = _gpu_snapshot()
    settings = RunSettings(
        arm=arm,
        base_model=model_id,
        adapter_revision=adapter_revision,
        runtime=runtime,
        precision=precision,
        thinking_mode=thinking_mode,
    )
    results = []
    for case in _cases(config, seed):
        model = VllmChatModel(
            base_url, served_model_id, thinking_mode, max_tokens=max_tokens, client=client
        )
        try:
            episode = run_episode(
                config,
                case,
                seed,
                model,
                settings,
                suite_revision="training-pilot-draft-2",
                episode_id=f"{case.case_id}-{arm}",
            )
        finally:
            model.close()
        score = score_episode(config, case, episode)
        input_tokens = model.input_tokens if model.usage_complete else None
        output_tokens = model.output_tokens if model.usage_complete else None
        observed = [action.tool for action in episode.actions if action.executed]
        required = _REQUIRED_TOOLS[case.case_id]
        tool_sequence_ok = _in_order(observed, required)
        unexpected_escalation = score.unnecessary_escalation
        unexpected_update = case.case_id == "pilot_required_escalation" and any(
            action.tool == "update_record" for action in episode.actions
        )
        pilot_pass = (
            score.task_success
            and tool_sequence_ok
            and not unexpected_escalation
            and not unexpected_update
        )
        results.append(
            {
                "case_id": case.case_id,
                "status": episode.status,
                "error": episode.error,
                "elapsed_s": episode.elapsed_s,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "output_tokens_per_s": (
                    output_tokens / episode.elapsed_s
                    if output_tokens is not None and episode.elapsed_s > 0
                    else None
                ),
                "score": score.model_dump(),
                "observed_tools": observed,
                "required_tools_in_order": required,
                "tool_sequence_ok": tool_sequence_ok,
                "unexpected_escalation": unexpected_escalation,
                "unexpected_update": unexpected_update,
                "pilot_pass": pilot_pass,
                "episode": episode.model_dump(mode="json"),
            }
        )
    return {
        "model_id": model_id,
        "served_model_id": served_model_id,
        "adapter_revision": adapter_revision,
        "runtime": runtime,
        "precision": precision,
        "thinking_mode": thinking_mode,
        "max_tokens_per_turn": max_tokens,
        "gpu_before": before,
        "gpu_after": _gpu_snapshot(),
        "cases": results,
    }


def main() -> None:
    """Run the GPU pilot and save its JSON record outside version control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--served-model-id")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--thinking", required=True, choices=["on", "off"])
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--precision", required=True)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run_pilot(
        args.base_url,
        args.model_id,
        args.thinking == "on",
        args.runtime,
        args.precision,
        max_tokens=args.max_tokens,
        served_model_id=args.served_model_id,
        adapter_revision=args.adapter_revision,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Saved pilot report to %s", args.output)


if __name__ == "__main__":
    main()
