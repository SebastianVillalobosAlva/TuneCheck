"""One request on a served model: the other sections' real code inside the states.

integration.py runs every state on fakes. This module plugs in the real code
each section has on main, so a run's numbers come from a model a vLLM server
answers for, Sandbox's engine, oracle and scorer, and Audit's report writer:

- PREFLIGHT runs Training's run_preflight against the base model's server. A
  blocked preflight ends the run in BLOCKED with every reason (hard rule 1).
- AUDIT_RUN checks the live server with Training's prepare_audit_arms, then
  runs Sandbox's compare through Training's run_audit, which checks the server
  again afterwards. Base and candidate share one server, one runtime, one
  precision and one thinking setting, all taken from the RunConfig (hard rule 5).
- INVESTIGATE saves Audit's report beside the comparison.
- AWAITING_APPROVAL and REPORT_READY wait for a person (pause and resume).

What is not real yet, so nobody reads more into these runs than they hold:

- REQUEST takes a RunConfig the caller wrote. The orchestrator does not turn a
  request into a config yet.
- Only an existing adapter can be the candidate. Training inside a run needs
  Training's job wired to a GPU worker; a config with source "train" fails at
  DATA and says so.
- DATA checks no dataset, since an existing adapter brings none.
- The suite is the workflow's draft suite. A person approves it at
  AWAITING_APPROVAL, but no frozen suite exists on main yet (#63), so the
  saved outputs say suite_frozen is False.
- The report is Audit's fake auditor's (write_report). The auditor agent is #32.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from tunecheck.contracts import RunConfig
from tunecheck.platform.database import Usage
from tunecheck.platform.handlers import CONFIG_KEY, Handler, RunContext, Step, stub_handlers
from tunecheck.platform.states import State
from tunecheck.sandbox import Comparison, load_draft_suite, load_seed_state, load_workflow
from tunecheck.training import PreflightResult, run_preflight
from tunecheck.training.audit_serving import (
    SERVING_CHECK_FILE,
    AuditArms,
    prepare_audit_arms,
    run_audit,
)

logger = logging.getLogger(__name__)

# The comparison and Audit's report go in runs_dir/<run_id>/AUDIT_DIR, apart from
# the run's own files (cost_and_latency.json, preflight reports).
AUDIT_DIR = "audit"
# Server errors one case may have before the run stops (Sandbox's default).
MAX_SERVER_ERRORS_PER_CASE = 2


@dataclass(frozen=True)
class ServingTarget:
    """The vLLM server a run audits on, and the limits every episode runs under.

    The model, its revision, the precision and the thinking setting come from
    the RunConfig, not from here, so a run cannot audit something its config
    does not name.

    Attributes:
        base_url: The server's URL, ending in /v1. Preflight takes only a
            loopback address (reach the GPU VM through an SSH tunnel).
        runtime: The vLLM version the server must report, such as "vllm-0.32.0".
        candidate_model_id: The name the server serves the adapter under.
        adapter_path: The adapter's folder on the server's host. Its files are
            checked against the adapter's Hub commit in the RunConfig.
        gpu_usd_per_hour: What the GPU costs. None if unknown; a run's spend
            is then saved as unknown, not as zero.
        max_turns: Most model turns per episode.
        max_tool_calls: Most executed tool calls per episode.
        max_tokens: Most new tokens per model reply.
        timeout_s: HTTP timeout per request.
        max_output_tokens: Output budget per episode.
        max_elapsed_s: Time allowance per episode.
        max_error_episodes: Most episodes per arm that may end in a model error.
        client: HTTP client to reuse; mainly for tests.
    """

    base_url: str
    runtime: str
    candidate_model_id: str
    adapter_path: Path
    gpu_usd_per_hour: float | None = None
    max_turns: int = 20
    max_tool_calls: int = 50
    max_tokens: int = 1024
    timeout_s: float = 120
    max_output_tokens: int = 8192
    max_elapsed_s: float = 300
    max_error_episodes: int = 0
    client: httpx.Client | None = None


Preflight = Callable[[RunConfig, ServingTarget, Path], PreflightResult]
ArmsBuilder = Callable[[RunConfig, ServingTarget], AuditArms]
ReportWriter = Callable[[Path], Path]


def _limits(
    target: ServingTarget,
) -> dict[str, float | int]:
    """The per-request and per-episode limits, the same for preflight and both arms."""
    return {
        "max_tokens": target.max_tokens,
        "timeout_s": target.timeout_s,
        "max_output_tokens": target.max_output_tokens,
        "max_elapsed_s": target.max_elapsed_s,
    }


def _training_preflight(
    config: RunConfig,
    target: ServingTarget,
    output: Path,
) -> PreflightResult:
    """Training's preflight on the base model, under the run's own settings."""
    return run_preflight(
        config.workflow,
        target.base_url,
        config.base_model,
        config.thinking_mode,
        target.runtime,
        config.precision,
        output=output,
        client=target.client,
        max_turns=target.max_turns,
        max_tool_calls=target.max_tool_calls,
        **_limits(target),
    )


def _adapter_parts(
    config: RunConfig,
) -> tuple[str, str]:
    """Split the candidate's <repo_id>@<commit> into its repo and commit."""
    adapter = config.candidate.adapter
    if config.candidate.source != "existing_adapter" or adapter is None:
        raise ValueError("a served run audits an existing adapter only")
    repo, commit = adapter.split("@")
    return repo, commit


def _training_arms(
    config: RunConfig,
    target: ServingTarget,
) -> AuditArms:
    """Training's check of the live server, with every claim taken from the RunConfig."""
    repo, commit = _adapter_parts(config)
    return prepare_audit_arms(
        base_url=target.base_url,
        model_id=config.base_model,
        candidate_model_id=target.candidate_model_id,
        adapter_path=target.adapter_path,
        adapter_revision=commit,
        adapter_repo=repo,
        runtime=target.runtime,
        precision=config.precision,
        thinking_mode=config.thinking_mode,
        base_revision=config.base_revision,
        client=target.client,
        **_limits(target),
    )


def _audit_report(
    audit_dir: Path,
) -> Path:
    """Audit's report for an imported adapter, reused if an earlier attempt saved it."""
    from tunecheck.audit import REPORT_FILE, load_report, write_report

    try:
        return write_report(
            audit_dir,
            candidate_source="imported",
            dataset_revision=None,
            sealed_mapping_sha256=None,
        )
    except FileExistsError:
        load_report(audit_dir)  # Raises if the saved report no longer loads.
        logger.info(f"{audit_dir}: reusing the report an earlier attempt saved")
        return audit_dir / REPORT_FILE


def _audit_usage(
    comparison: Comparison,
    gpu_usd_per_hour: float | None,
) -> Usage | None:
    """Tokens and GPU cost of both arms, or None when any part is unknown."""
    arms = (comparison.base, comparison.candidate)
    tokens = [(arm.input_tokens, arm.output_tokens) for arm in arms]
    if gpu_usd_per_hour is None or any(None in pair for pair in tokens):
        return None
    seconds = sum(arm.episode_seconds for arm in arms)
    return Usage(
        gpu_usd=seconds / 3600 * gpu_usd_per_hour,
        input_tokens=sum(pair[0] for pair in tokens),
        output_tokens=sum(pair[1] for pair in tokens),
    )


def _next_preflight_path(
    run_dir: Path,
) -> Path:
    """A new file for each preflight attempt, so a retry keeps the earlier evidence."""
    run_dir.mkdir(parents=True, exist_ok=True)
    attempt = len(list(run_dir.glob("preflight-*.json"))) + 1
    return run_dir / f"preflight-{attempt}.json"


def served_run_handlers(
    config: RunConfig,
    target: ServingTarget,
    runs_dir: Path,
    preflight: Preflight = _training_preflight,
    build_arms: ArmsBuilder = _training_arms,
    write_report: ReportWriter = _audit_report,
) -> dict[State, Handler]:
    """Handlers that take one request through every state on a served model.

    Args:
        config: The run's config. REQUEST saves it as the run's config.
        target: The vLLM server, and the limits every episode runs under.
        runs_dir: Each run saves its files in runs_dir/<run_id>, and its
            comparison and report in runs_dir/<run_id>/audit.
        preflight: Takes the config, the target and a new report path, and
            returns Training's PreflightResult. Defaults to run_preflight.
        build_arms: Takes the config and the target, and returns both arms
            once the live server is verified. Defaults to prepare_audit_arms.
        write_report: Takes the audit folder, and returns the report it saved.

    Returns:
        One handler per state, for run_request and resume_run. The waiting
        states keep their stubs, which go where the person's decision leads.
    """
    saved_config = config.model_dump(mode="json")

    def request(run: RunContext) -> Step:
        return Step(
            State.CONFIGURED, "config given with the request", Usage(), {CONFIG_KEY: saved_config}
        )

    def preflight_step(run: RunContext) -> Step:
        result = preflight(run.config, target, _next_preflight_path(runs_dir / run.run_id))
        outputs = {"preflight_version": result.preflight_version, "checks": result.checks}
        if not result.passed:
            return Step(
                State.BLOCKED, result.summary, None, outputs | {"retryable": result.retryable}
            )
        return Step(State.DATA, result.summary, None, outputs)

    def data(run: RunContext) -> Step:
        if run.config.candidate.source != "existing_adapter":
            return Step(
                State.FAILED,
                "training inside a run is not wired yet; audit an existing adapter",
                Usage(),
            )
        return Step(State.TRAINING, "existing adapter: no dataset to check", Usage())

    def training(run: RunContext) -> Step:
        adapter = run.config.candidate.adapter
        return Step(
            State.AUDIT_RUN, "existing adapter: nothing to train", Usage(), {"adapter": adapter}
        )

    def suite_check(run: RunContext) -> Step:
        return Step(
            State.EVAL_DRAFT, "no frozen suite on main yet; the draft goes to a person", Usage()
        )

    def eval_draft(run: RunContext) -> Step:
        suite = load_draft_suite(run.config.workflow)
        outputs = {"suite_ref": suite.ref, "cases": len(suite.cases)}
        return Step(
            State.AWAITING_APPROVAL, f"draft suite {suite.ref} waits for a person", Usage(), outputs
        )

    def suite_frozen(run: RunContext) -> Step:
        suite_ref = run.outputs[State.EVAL_DRAFT]["suite_ref"]
        outputs = {"suite_ref": suite_ref, "suite_frozen": False}
        return Step(
            State.AUDIT_RUN, "draft suite approved by a person; not frozen", Usage(), outputs
        )

    def audit_run(run: RunContext) -> Step:
        audit_dir = runs_dir / run.run_id / AUDIT_DIR
        comparison = _run_audit(run, audit_dir)
        outputs = {
            "run_dir": str(audit_dir),
            "suite_ref": comparison.base.suite_ref,
            "cases": len(comparison.base.scores),
            "runtime": comparison.base.settings.runtime,
            "precision": comparison.base.settings.precision,
            "thinking_mode": comparison.base.settings.thinking_mode,
            "adapter_revision": comparison.candidate.settings.adapter_revision,
            "model_error_episodes": {
                arm.settings.arm: arm.error_episodes
                for arm in (comparison.base, comparison.candidate)
            },
            "task_successes": {
                arm.settings.arm: sum(score.task_success for score in arm.scores)
                for arm in (comparison.base, comparison.candidate)
            },
        }
        usage = _audit_usage(comparison, target.gpu_usd_per_hour)
        return Step(State.INVESTIGATE, "both arms served, run and scored", usage, outputs)

    def _run_audit(run: RunContext, audit_dir: Path) -> Comparison:
        approved = run.outputs[State.SUITE_FROZEN]["suite_ref"]
        workflow = load_workflow(run.config.workflow)
        suite = load_draft_suite(run.config.workflow)
        if suite.ref != approved:
            raise ValueError(f"the draft suite is {suite.ref} now, not {approved} as approved")
        return run_audit(
            build_arms(run.config, target),
            workflow,
            suite,
            load_seed_state(workflow),
            run_id=run.run_id,
            out_dir=audit_dir,
            resume=(audit_dir / SERVING_CHECK_FILE).exists(),
            max_turns=target.max_turns,
            max_tool_calls=target.max_tool_calls,
            max_error_episodes=target.max_error_episodes,
            max_server_errors_per_case=MAX_SERVER_ERRORS_PER_CASE,
        )

    def investigate(run: RunContext) -> Step:
        path = write_report(Path(run.outputs[State.AUDIT_RUN]["run_dir"]))
        return Step(State.REPORT_READY, "report saved", Usage(), {"report_path": str(path)})

    handlers = stub_handlers()
    handlers.update(
        {
            State.REQUEST: request,
            State.PREFLIGHT: preflight_step,
            State.DATA: data,
            State.TRAINING: training,
            State.SUITE_CHECK: suite_check,
            State.EVAL_DRAFT: eval_draft,
            State.SUITE_FROZEN: suite_frozen,
            State.AUDIT_RUN: audit_run,
            State.INVESTIGATE: investigate,
        }
    )
    return handlers


def load_served_run(
    path: Path,
) -> tuple[RunConfig, ServingTarget]:
    """Read a served run's config and server from one JSON file.

    The file holds {"config": <RunConfig>, "serving": <ServingTarget fields>},
    for example:

        {"config": {"base_model": "Qwen/Qwen3-8B", "base_revision": "<40 hex>",
                    "thinking_mode": false, "workflow": "customer_support_v1",
                    "precision": "bf16",
                    "candidate": {"source": "existing_adapter",
                                  "adapter": "<owner>/<repo>@<40 hex>"}},
         "serving": {"base_url": "http://localhost:8000/v1", "runtime": "vllm-0.32.0",
                     "candidate_model_id": "candidate",
                     "adapter_path": "/home/exouser/adapters/candidate"}}

    Args:
        path: The JSON file.

    Returns:
        The RunConfig and the ServingTarget.

    Raises:
        ValueError: If the file is not that shape, or the config does not validate.
    """
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != {"config", "serving"}:
        raise ValueError(f"{path} must hold exactly 'config' and 'serving'")
    serving = dict(data["serving"])
    if "client" in serving:
        raise ValueError("'client' cannot be set from a file")
    serving["adapter_path"] = Path(serving.get("adapter_path", ""))
    try:
        target = ServingTarget(**serving)
    except TypeError as exc:
        raise ValueError(f"{path}: bad 'serving' fields: {exc}") from None
    return RunConfig.model_validate(data["config"]), target
