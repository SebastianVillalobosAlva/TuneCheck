"""Serve the base model and a candidate adapter for one audit run (hard rule 5).

An audit compares two arms: the base model, and the same base model with a
LoRA adapter loaded on top. Both must run in one vLLM server, on the same base
weights, at the same precision. This module does two things:

- serve_command builds the one `vllm serve` command for that server, so every
  audit starts it the same way;
- prepare_audit_arms checks the live server (collect_provenance) and, only if
  every claim is verified, returns what Sandbox's compare takes: a model
  factory and RunSettings for each arm. The two factories differ in the model
  id and in nothing else.

If the server cannot prove a claim, prepare_audit_arms raises before any
episode runs. AuditArms.verify_unchanged repeats the check after the audit, so
a server restarted on other weights during the run is caught.

Nothing here needs a GPU: the checks read the server over HTTP. Running a real
server, and timing it, is still a job for the GPU worker.
"""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from tunecheck.contracts import Case
from tunecheck.sandbox import RunSettings, check_parity
from tunecheck.training.provenance import BASE_REVISION, collect_provenance
from tunecheck.training.serving import VllmChatModel

logger = logging.getLogger(__name__)

_DTYPES: dict[str, str] = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


class ServingNotVerifiedError(RuntimeError):
    """The live server did not prove what the audit needs. No episode may run.

    Attributes:
        errors: Each claim that failed, in words.
    """

    def __init__(
        self,
        errors: list[str],
    ) -> None:
        """Keep the failed claims and put them in the message."""
        self.errors = list(errors)
        super().__init__("serving is not verified: " + "; ".join(self.errors))


def serve_command(
    model_id: str,
    base_revision: str,
    adapters: Mapping[str, Path],
    precision: str = "bf16",
    host: str = "127.0.0.1",
    port: int = 8000,
    max_model_len: int = 1536,
    max_lora_rank: int = 8,
) -> list[str]:
    """Build the `vllm serve` command for one base model and its adapters.

    One server holds the base weights once and loads each adapter on top, so
    the base and every candidate share weights, runtime, and precision. Run it
    with VLLM_SERVER_DEV_MODE=1 set, which turns on /server_info for the check.

    Args:
        model_id: Hub id of the base model.
        base_revision: The base model's full 40-character Hub commit.
        adapters: Served name to local adapter folder, one per candidate.
        precision: bf16, fp16, or fp32. Both arms get this one value.
        host: Address to listen on. Keep it local; reach it over an SSH tunnel.
        port: Port to listen on.
        max_model_len: Longest prompt plus reply, in tokens.
        max_lora_rank: Highest adapter rank the server accepts.

    Returns:
        The command as a list of arguments.

    Raises:
        ValueError: If the revision is not a full commit, the precision is not
            known, there is no adapter, or an adapter name is not plain.
    """
    if len(base_revision) != 40 or set(base_revision) - set("0123456789abcdef"):
        raise ValueError("base_revision must be a full 40-character commit, not a branch name")
    if precision not in _DTYPES:
        raise ValueError(f"precision must be one of {sorted(_DTYPES)}, got {precision!r}")
    if not adapters:
        raise ValueError("an audit server needs at least one adapter to serve")
    for name in adapters:
        if not name or not name.replace("-", "").replace("_", "").isalnum() or name == model_id:
            raise ValueError(f"adapter name {name!r} must be letters, digits, - or _")
    command = ["vllm", "serve", model_id, "--revision", base_revision]
    command += ["--host", host, "--port", str(port), "--dtype", _DTYPES[precision]]
    command += ["--max-model-len", str(max_model_len), "--enforce-eager"]
    command += ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
    command += ["--reasoning-parser", "qwen3", "--enable-lora"]
    command += ["--max-lora-rank", str(max_lora_rank), "--lora-modules"]
    command += [f"{name}={path}" for name, path in adapters.items()]
    return command


@dataclass(frozen=True)
class AuditArms:
    """Both arms of one audit, ready for Sandbox's compare.

    Attributes:
        base_settings: How the base arm is served.
        candidate_settings: The same, plus the adapter's content digest.
        base_model_for_case: Returns a new base model for each case.
        candidate_model_for_case: Returns a new candidate model for each case.
        evidence: What the live server reported when the arms were prepared.
        inference_settings: The limits both arms' models were built with.
    """

    base_settings: RunSettings
    candidate_settings: RunSettings
    base_model_for_case: Callable[[Case], VllmChatModel]
    candidate_model_for_case: Callable[[Case], VllmChatModel]
    evidence: dict[str, Any]
    inference_settings: dict[str, Any]
    _recheck: Callable[[], dict[str, Any]]

    def verify_unchanged(self) -> None:
        """Check the server again, after the audit, against what it reported before.

        Raises:
            ServingNotVerifiedError: If a claim no longer holds, or the server
                now reports other weights, runtime, precision, or adapter bytes.
        """
        result = self._recheck()
        if not result["verified"]:
            raise ServingNotVerifiedError(result["errors"])
        changed = sorted(
            key
            for key in self.evidence.keys() | result["evidence"].keys()
            if self.evidence.get(key) != result["evidence"].get(key)
        )
        if changed:
            raise ServingNotVerifiedError([f"the server changed during the audit: {changed}"])


def prepare_audit_arms(
    base_url: str,
    model_id: str,
    candidate_model_id: str,
    adapter_path: Path,
    adapter_revision: str,
    runtime: str,
    precision: str,
    thinking_mode: bool,
    base_revision: str = BASE_REVISION,
    adapter_repo: str | None = None,
    seed: int | None = None,
    prompt_variant: str = "default",
    max_tokens: int = 1024,
    timeout_s: float = 120,
    max_output_tokens: int = 8192,
    max_elapsed_s: float = 300,
    client: httpx.Client | None = None,
) -> AuditArms:
    """Check the live server, then build both arms for one audit run.

    Args:
        base_url: Server URL ending in /v1.
        model_id: Hub id of the base model, as served.
        candidate_model_id: The name the adapter is served under.
        adapter_path: The adapter's folder on the server's host.
        adapter_revision: "sha256:<digest>" of the adapter, or its Hub commit
            (then adapter_repo is needed).
        runtime: The vLLM version the audit expects, such as "vllm-0.32.0".
        precision: bf16, fp16, or fp32, for both arms.
        thinking_mode: The Qwen3 thinking setting, for both arms.
        base_revision: The base model's full Hub commit.
        adapter_repo: Hub repo of the adapter, when adapter_revision is a commit.
        seed: Decoding seed recorded for both arms, or None for greedy.
        prompt_variant: Sandbox prompt variant, for both arms.
        max_tokens: Most new tokens per model reply, for both arms.
        timeout_s: HTTP timeout per request, for both arms.
        max_output_tokens: Output budget per episode, for both arms.
        max_elapsed_s: Time allowance per episode, for both arms.
        client: HTTP client to reuse; mainly for tests.

    Returns:
        The arms, with the server's evidence for the run record.

    Raises:
        ServingNotVerifiedError: If the live server does not prove the base
            model, its revision, the runtime, the precision, or the adapter.
        ValueError: If a limit is invalid, or the two arms would differ.
    """

    def recheck() -> dict[str, Any]:
        return collect_provenance(
            base_url=base_url,
            model_id=model_id,
            runtime=runtime,
            precision=precision,
            base_revision=base_revision,
            candidate_model_id=candidate_model_id,
            adapter_path=adapter_path,
            adapter_repo=adapter_repo,
            adapter_revision=adapter_revision,
            client=client,
        )

    result = recheck()
    if not result["verified"]:
        raise ServingNotVerifiedError(result["errors"])
    evidence = result["evidence"]
    shared = {
        "base_model": model_id,
        "runtime": evidence["runtime"],
        "precision": precision,
        "thinking_mode": thinking_mode,
        "seed": seed,
        "prompt_variant": prompt_variant,
    }
    base_settings = RunSettings(arm="base", **shared)
    candidate_settings = RunSettings(
        arm="candidate", adapter_revision=f"sha256:{evidence['adapter_bundle_sha256']}", **shared
    )
    check_parity(base_settings, candidate_settings)
    limits = {
        "max_tokens": max_tokens,
        "timeout_s": timeout_s,
        "max_output_tokens": max_output_tokens,
        "max_elapsed_s": max_elapsed_s,
    }

    def factory(
        served_model: str,
    ) -> Callable[[Case], VllmChatModel]:
        # The only argument that differs between the arms is the served model id.
        return lambda case: VllmChatModel(
            base_url, served_model, thinking_mode, client=client, **limits
        )

    # Build one model now, so bad limits are refused here and not at the first episode.
    VllmChatModel(base_url, model_id, thinking_mode, client=client, **limits).close()
    logger.info(f"audit arms ready: {model_id} and {candidate_model_id} on {evidence['runtime']}")
    return AuditArms(
        base_settings=base_settings,
        candidate_settings=candidate_settings,
        base_model_for_case=factory(model_id),
        candidate_model_for_case=factory(candidate_model_id),
        evidence=evidence,
        inference_settings={"thinking_mode": thinking_mode, **limits},
        _recheck=recheck,
    )
