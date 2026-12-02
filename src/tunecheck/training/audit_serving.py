"""Serve the base model and a candidate adapter for one audit run (hard rule 5).

An audit compares two arms: the base model, and the same base model with a
LoRA adapter loaded on top. Both must run in one vLLM server, on the same base
weights, at the same precision. This module does two things:

- serve_command builds the one `vllm serve` command for that server, so every
  audit starts it the same way;
- prepare_audit_arms checks the live server (collect_provenance) and, only if
  every claim is verified, returns what Sandbox's compare takes: a model
  factory and RunSettings for each arm. The two factories differ in the model
  id and in nothing else;
- run_audit runs compare on those arms and then checks the server again, and
  writes the result of that check next to the comparison's files.

If the server cannot prove a claim, prepare_audit_arms raises before any
episode runs. A server restarted on other weights during the run is caught by
run_audit, and serving-check.json in the run's folder then says "failed". A
server that cannot be read at that second check leaves the file "running", so
a resume can check it again.

Decoding is greedy (temperature 0) and no seed is sent, so both arms record
seed None.

Nothing here needs a GPU: the checks read the server over HTTP. Running a real
server, and timing it, is still a job for the GPU worker.
"""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from tunecheck.contracts import Case, Suite, WorkflowConfig
from tunecheck.sandbox import Comparison, RunSettings, check_parity, compare, load_comparison
from tunecheck.training.provenance import BASE_REVISION, collect_provenance
from tunecheck.training.serving import VllmChatModel

logger = logging.getLogger(__name__)

_DTYPES: dict[str, str] = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
_UNAVAILABLE = "provenance evidence unavailable or malformed"

_PASSED = "passed"
_RUNNING = "running"

SERVING_CHECK_FILE = "serving-check.json"
# Written into serving-check.json. Files with no check_version were written by
# version 1, where a server that could not be read at the second check gave
# "failed" and a resume accepted any status but "failed".
# 2 refused a resume of a folder that said "passed"; 3 loads it unchanged, so a
# caller that resumes after a crash past AUDIT_RUN gets the same comparison.
SERVING_CHECK_VERSION = "training-serving-check-3"


def _not_verified(
    errors: list[str],
) -> "ServingNotVerifiedError":
    """Pick the error class: the server could not be read, or it serves the wrong thing."""
    if errors and all(error.startswith(_UNAVAILABLE) for error in errors):
        return ServingEvidenceUnavailableError(errors)
    return ServingNotVerifiedError(errors)


def _write_check(
    path: Path,
    status: str,
    evidence: dict[str, Any],
    errors: list[str],
) -> None:
    """Write serving-check.json: running, passed, or failed, with the server's evidence."""
    record = {
        "check_version": SERVING_CHECK_VERSION,
        "status": status,
        "evidence": evidence,
        "errors": errors,
    }
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _read_earlier_check(
    path: Path,
) -> dict[str, Any]:
    """Read serving-check.json from an earlier attempt, or refuse it if it is malformed."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ServingNotVerifiedError([f"{path} is not readable JSON: {error}"]) from error
    if not isinstance(saved, dict):
        raise ServingNotVerifiedError(
            [f"{path} must hold a JSON object, not {type(saved).__name__}"]
        )
    return saved


def _check_earlier_attempt(
    out_dir: Path,
    evidence: dict[str, Any],
) -> bool:
    """Refuse to resume a run that did not stop mid-run, or that ran on another server.

    Only "running" may be resumed. "passed" is a finished run: it returns True,
    and the caller loads it without writing or checking anything again. Every
    other status is refused, as Sandbox's require_passed_checks(allow_running=True)
    does.
    """
    path = out_dir / SERVING_CHECK_FILE
    if not path.exists():
        if out_dir.exists():
            raise ServingNotVerifiedError(
                [f"{out_dir} has no {SERVING_CHECK_FILE}, so its server cannot be vouched for"]
            )
        return False
    saved = _read_earlier_check(path)
    status = saved.get("status")
    if status == _PASSED:
        return True
    if status != _RUNNING:
        raise ServingNotVerifiedError(
            [
                f'{path} says status {status!r}, not "running", so the run cannot be resumed: '
                f"{saved.get('errors')}"
            ]
        )
    if saved.get("evidence") != json.loads(json.dumps(evidence)):
        raise ServingNotVerifiedError(
            [f"the server changed since the earlier attempt in {out_dir}"]
        )
    return False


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


class ServingEvidenceUnavailableError(ServingNotVerifiedError):
    """The server could not be read, or its reply could not be parsed.

    The server may be down or still starting, so a retry can pass. Every other
    ServingNotVerifiedError means the server answered and serves the wrong
    thing, and a retry will not help.
    """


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

        run_audit calls this and records the result; call it yourself only
        after running compare by hand. A failed check means the run is
        discarded.

        Raises:
            ServingEvidenceUnavailableError: If the server cannot be read now.
            ServingNotVerifiedError: If a claim no longer holds, or the server
                now reports other weights, runtime, precision, or adapter bytes.
        """
        result = self._recheck()
        if not result["verified"]:
            raise _not_verified(result["errors"])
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
        prompt_variant: Sandbox prompt variant, for both arms.
        max_tokens: Most new tokens per model reply, for both arms.
        timeout_s: HTTP timeout per request, for both arms.
        max_output_tokens: Output budget per episode, for both arms.
        max_elapsed_s: Time allowance per episode, for both arms.
        client: HTTP client to reuse; mainly for tests.

    Both arms decode greedily (temperature 0) and send no seed, so both
    RunSettings record seed None.

    Returns:
        The arms, with the server's evidence for the run record.

    Raises:
        ServingEvidenceUnavailableError: If the server cannot be read; a retry
            once it is up may pass.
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
        raise _not_verified(result["errors"])
    evidence = result["evidence"]
    shared = {
        "base_model": model_id,
        "base_revision": f"hub:{base_revision}",
        "runtime": evidence["runtime"],
        "precision": precision,
        "thinking_mode": thinking_mode,
        "seed": None,  # VllmChatModel sends temperature 0 and no seed.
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


def run_audit(
    arms: AuditArms,
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    *,
    run_id: str,
    out_dir: Path,
    resume: bool = False,
    max_turns: int = 20,
    max_tool_calls: int = 50,
    max_error_episodes: int = 0,
    max_server_errors_per_case: int = 2,
    suite_file_sha256: str | None = None,
) -> Comparison:
    """Run Sandbox's compare on both arms, then check that the server did not change.

    out_dir gets compare's files plus serving-check.json. It says "running"
    while compare runs, then "passed" or "failed" once the server is checked
    again. "failed" means the server answered and changed. If the server cannot
    be read at that check, the file stays "running" with the error in "errors",
    and a resume checks the server again. The file also keeps the server's
    evidence from when the arms were prepared, so a resume on a changed server
    is refused.

    A "failed" run must be discarded. Sandbox's load_comparison reads this file
    as a run check (tunecheck.sandbox.run_checks) and refuses the folder unless it
    says "passed", so a "running" file left by a run that died is refused too.
    A folder with no serving-check.json still loads, because Sandbox allows a
    folder with no check files, so a caller that needs the server check must
    confirm comparison.run_checks.get("serving") == "passed".
    read_comparison_unchecked does not check it.

    Args:
        arms: From prepare_audit_arms.
        config: The workflow.
        suite: The suite both arms run.
        seed_state: The workflow's seed state.
        run_id: Id for this comparison.
        out_dir: A new folder for the run, or the folder to resume.
        resume: Continue a run that run_audit started in out_dir and that
            stopped before its check passed, so serving-check.json says
            "running". A folder that already says "passed" is loaded with
            load_comparison and returned as it is: no request is sent and no
            file is written, so a caller that resumes after a crash past this
            point gets the same comparison. Every other status is refused, as
            Sandbox refuses it.
        max_turns: As in compare.
        max_tool_calls: As in compare.
        max_error_episodes: As in compare.
        max_server_errors_per_case: As in compare.
        suite_file_sha256: For a frozen suite, the digest
            load_frozen_suite_with_digest returned with it. compare records it
            so the run shows which suite file it used. None for a draft suite.

    Returns:
        The Comparison, once the server has passed its second check.

    Raises:
        FileExistsError: If out_dir exists and resume is False.
        ServingEvidenceUnavailableError: If the server cannot be read at the
            second check. The file stays "running", so a resume may pass.
        ServingNotVerifiedError: If the server changed during the run (the
            file then says "failed"), or, on resume, if serving-check.json is
            missing, is not a JSON object, says any status but "running" or
            "passed", or holds another server's evidence.
        Exception: Anything compare raises; serving-check.json stays "running".
    """
    if resume:
        if _check_earlier_attempt(out_dir, arms.evidence):
            logger.info(f"audit {run_id}: {out_dir} already passed; loading it unchanged")
            return load_comparison(out_dir, config, suite, seed_state)
    else:
        out_dir.mkdir(parents=True)  # Raises FileExistsError: never overwrite an earlier run.
    out_dir.mkdir(parents=True, exist_ok=True)
    check_path = out_dir / SERVING_CHECK_FILE
    _write_check(check_path, "running", arms.evidence, [])
    comparison = compare(
        config,
        suite,
        seed_state,
        base_model_for_case=arms.base_model_for_case,
        candidate_model_for_case=arms.candidate_model_for_case,
        base_settings=arms.base_settings,
        candidate_settings=arms.candidate_settings,
        run_id=run_id,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        max_error_episodes=max_error_episodes,
        max_server_errors_per_case=max_server_errors_per_case,
        suite_file_sha256=suite_file_sha256,
        out_dir=out_dir,
        # out_dir exists now, for serving-check.json. With nothing saved yet, compare starts fresh.
        resume=True,
    )
    try:
        arms.verify_unchanged()
    except ServingEvidenceUnavailableError as exc:
        # Nothing is known to have changed, so the run is not failed: a resume checks again.
        _write_check(check_path, _RUNNING, arms.evidence, exc.errors)
        logger.error(f"audit {run_id}: server unreadable; resume {out_dir} once it is up")
        raise
    except ServingNotVerifiedError as exc:
        _write_check(check_path, "failed", arms.evidence, exc.errors)
        logger.error(f"audit {run_id}: the server changed during the run; discard {out_dir}")
        raise
    _write_check(check_path, "passed", arms.evidence, [])
    return comparison
