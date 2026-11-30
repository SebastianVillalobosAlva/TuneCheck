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
  A model server error, or a server too far down to pass the serving check,
  sends the comparison again, resuming it, up to serving.max_audit_attempts
  calls; the config's eval.max_server_errors_per_case still caps each case.
  Either limit ends the run in FAILED, naming why (orchestrator.MAX_AUDIT_ATTEMPTS
  says which comes first). AUDIT_RUN saves audit_attempts; the GPU time of the
  failed requests is not in the spend.
- INVESTIGATE saves Audit's report beside the comparison.
- AWAITING_APPROVAL and REPORT_READY wait for a person (pause and resume).

What is not real yet, so nobody reads more into these runs than they hold:

- REQUEST takes a RunConfig the caller wrote. The orchestrator does not turn a
  request into a config yet.
- Only an existing, unsealed adapter can be the candidate, decoded greedily. A
  config asking for training, a sealed candidate or seeded decoding is rejected
  at REQUEST with the reason, before any GPU work (unsupported_config_reasons),
  rather than run as something else.
- DATA checks no dataset, since an existing adapter brings none.
- With no suite named in the config, the suite is the workflow's draft suite.
  A person approves it at AWAITING_APPROVAL, and the saved outputs say
  suite_frozen is False.
- A config naming a frozen suite (eval.suite = <workflow>@<revision>) skips the
  draft: SUITE_CHECK loads it from suites/frozen/ with its file digest, and the
  run goes to SUITE_FROZEN without asking again, since a person approved it when
  it was frozen. The digest is passed to compare and checked again before the
  audit. Audit's report needs the flag rule's k for a frozen suite, so the run
  file must give it (serving.flag_k); REQUEST rejects the run otherwise.
  REQUEST saves flag_k with the run, and INVESTIGATE reads it back, so a resume
  with an edited run file cannot change the k a report uses.
- The report is Audit's fake auditor's (write_report). The auditor agent is #32.
"""

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

import httpx

from tunecheck.contracts import RunConfig, Suite
from tunecheck.platform.cost_report import GPU_BASIS_EPISODE_SECONDS, GPU_BASIS_KEY
from tunecheck.platform.database import Usage
from tunecheck.platform.handlers import CONFIG_KEY, Handler, RunContext, Step, stub_handlers
from tunecheck.platform.orchestrator import (
    AUDIT_RETRY_WAIT_S,
    MAX_AUDIT_ATTEMPTS,
    retry_server_errors,
    server_error_limit_step,
    server_unavailable_step,
)
from tunecheck.platform.states import State
from tunecheck.sandbox import (
    Comparison,
    ModelServerError,
    ServerErrorLimitReached,
    frozen_suite_revisions,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
)
from tunecheck.training import PreflightResult, run_preflight
from tunecheck.training.audit_serving import (
    SERVING_CHECK_FILE,
    AuditArms,
    ServingEvidenceUnavailableError,
    prepare_audit_arms,
    run_audit,
)

logger = logging.getLogger(__name__)

# What AUDIT_RUN retries: a chat request the server failed, and a serving check
# that could not read the server at all (down, or still loading the model).
_SERVER_DOWN = (ModelServerError, ServingEvidenceUnavailableError)

# The comparison and Audit's report go in runs_dir/<run_id>/AUDIT_DIR, apart from
# the run's own files (cost_and_latency.json, preflight reports).
AUDIT_DIR = "audit"
# The key under which REQUEST saves the run's flag_k (None for a draft suite).
FLAG_K_KEY = "flag_k"
# REQUEST saves the serving block under this key in its outputs. Every later
# served-run state compares it with the file it is running from.
SERVING_KEY = "serving"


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
        flag_k: Lost cases needed to flag the candidate, for Audit's report. A
            run on a frozen suite needs it; k is chosen on the calibration
            suite (evals/DESIGN.md, "Choosing k"). None for a draft suite.
        max_audit_attempts: Most calls of the comparison at AUDIT_RUN when the
            model server fails; each later call resumes the saved one.
        audit_retry_wait_s: Seconds before the second call, doubled before
            each later one, and never more than orchestrator.MAX_RETRY_WAIT_S.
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
    flag_k: int | None = None
    max_audit_attempts: int = MAX_AUDIT_ATTEMPTS
    audit_retry_wait_s: float = AUDIT_RETRY_WAIT_S
    client: httpx.Client | None = None

    def __post_init__(self) -> None:
        problems = _target_problems(self)
        if problems:
            raise ValueError("bad serving target: " + "; ".join(problems))


def _is_number(
    value: object,
) -> bool:
    """A finite int or float, not a bool."""
    return type(value) in (int, float) and math.isfinite(value)


def _target_problems(
    target: "ServingTarget",
) -> list[str]:
    """Every field of a ServingTarget with the wrong type or an out-of-range value."""
    problems = [
        f"{name} must be non-empty text"
        for name in ("base_url", "runtime", "candidate_model_id")
        if not isinstance(getattr(target, name), str) or not getattr(target, name).strip()
    ]
    if not isinstance(target.adapter_path, Path) or str(target.adapter_path) in ("", "."):
        problems.append("adapter_path must be the adapter's folder")
    for name in (
        "max_turns",
        "max_tool_calls",
        "max_tokens",
        "max_output_tokens",
        "max_audit_attempts",
    ):
        value = getattr(target, name)
        if type(value) is not int or value < 1:
            problems.append(f"{name} must be a whole number of at least 1, got {value!r}")
    if type(target.max_error_episodes) is not int or target.max_error_episodes < 0:
        problems.append("max_error_episodes must be a whole number of at least 0")
    for name in ("timeout_s", "max_elapsed_s"):
        value = getattr(target, name)
        if not _is_number(value) or value <= 0:
            problems.append(f"{name} must be a positive number, got {value!r}")
    wait = target.audit_retry_wait_s
    if not _is_number(wait) or wait < 0:
        problems.append(f"audit_retry_wait_s must be a number of at least 0, got {wait!r}")
    rate = target.gpu_usd_per_hour
    if rate is not None and (not _is_number(rate) or rate < 0):
        problems.append(f"gpu_usd_per_hour must be None or a number of at least 0, got {rate!r}")
    k = target.flag_k
    if k is not None and (type(k) is not int or k < 1):
        problems.append(f"flag_k must be None or a whole number of at least 1, got {k!r}")
    return problems


def serving_snapshot(
    target: ServingTarget,
) -> dict[str, object]:
    """The serving block as saved with the run at REQUEST: JSON-safe, without the client.

    Args:
        target: The server and limits a run audits on.

    Returns:
        Every ServingTarget field except the HTTP client, with the adapter
        folder as text. Equal snapshots mean the same serving details.
    """
    snapshot = {
        field.name: getattr(target, field.name)
        for field in fields(target)
        if field.name != "client"
    }
    snapshot["adapter_path"] = str(target.adapter_path)
    return json.loads(json.dumps(snapshot))


def _serving_change(
    run: RunContext,
    target: ServingTarget,
) -> str | None:
    """Why the serving block no longer matches what REQUEST saved, or None if it matches."""
    saved = run.outputs.get(State.REQUEST, {}).get(SERVING_KEY)
    if saved is None:
        return "no serving block was saved at REQUEST, so it cannot be checked"
    now = serving_snapshot(target)
    changed = sorted(name for name in now.keys() | saved.keys() if now.get(name) != saved.get(name))
    if not changed:
        return None
    return (
        "the serving block changed since REQUEST (" + ", ".join(changed) + "); "
        "the run began with other serving details. Start a new run"
    )


def unsupported_config_reasons(
    config: RunConfig,
) -> list[str]:
    """What a config asks for that a served run cannot do yet. Empty if it can run.

    Each would otherwise be ignored and the run would do something its config
    and its revision() do not say.

    Args:
        config: The run's config.

    Returns:
        One reason per field the served run cannot honour.
    """
    reasons = []
    if config.candidate.source != "existing_adapter":
        reasons.append("training inside a run is not wired yet; audit an existing adapter")
    if config.candidate.sealed_mapping_sha256 is not None:
        reasons.append(
            "a sealed candidate needs a sealed report, which a served run does not write"
        )
    if config.eval.decoding != "greedy":
        reasons.append("seeded decoding is not supported; the served arms decode greedily")
    return reasons


def _dir(
    suites_dir: Path | None,
) -> tuple[Path, ...]:
    """suites_dir as an optional last argument, so None keeps Sandbox's default."""
    return () if suites_dir is None else (suites_dir,)


def frozen_suite_reasons(
    config: RunConfig,
    target: ServingTarget,
    suites_dir: Path | None = None,
) -> list[str]:
    """Why a config's named frozen suite cannot run. Empty if none is named or it can.

    Checked at REQUEST, before any GPU work. Once the other checks pass, the
    suite is loaded (which re-checks every expected outcome and the workflow and
    seed hashes) to count its cases against flag_k, so a suite that fails those
    checks raises here. SUITE_CHECK loads it again and records its digest.

    Args:
        config: The run's config.
        target: The serving target, which carries flag_k.
        suites_dir: The folder holding frozen/. None means Sandbox's suites/.

    Returns:
        One reason per problem.
    """
    if config.eval.suite is None:
        return []
    workflow, revision = config.eval.suite.split("@")
    reasons = []
    if workflow != config.workflow:
        reasons.append(f"suite {config.eval.suite} is not for workflow {config.workflow}")
    elif revision not in frozen_suite_revisions(workflow, *_dir(suites_dir)):
        reasons.append(f"no frozen suite {config.eval.suite} has been saved")
    if target.flag_k is None:
        reasons.append(
            "a frozen suite's report needs the flag rule's k; set serving.flag_k "
            "(chosen on the calibration suite, evals/DESIGN.md)"
        )
    if reasons:
        return reasons
    # Audit refuses a k above the case count, but only at INVESTIGATE, after the
    # whole GPU run, so refuse it here.
    workflow_config = load_workflow(workflow)
    suite, _ = load_frozen_suite_with_digest(
        workflow_config, load_seed_state(workflow_config), revision, *_dir(suites_dir)
    )
    if target.flag_k > len(suite.cases):
        reasons.append(
            f"serving.flag_k is {target.flag_k}, more than the {len(suite.cases)} cases in "
            f"{config.eval.suite}, so nothing could be flagged"
        )
    return reasons


Preflight = Callable[[RunConfig, ServingTarget, Path], PreflightResult]
ArmsBuilder = Callable[[RunConfig, ServingTarget], AuditArms]
ReportWriter = Callable[[Path, int | None], Path]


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
    k: int | None,
    suites_dir: Path | None = None,
) -> Path:
    """Audit's report for an imported adapter, reused if an earlier attempt saved it."""
    from tunecheck.audit import REPORT_FILE, load_report, write_report

    try:
        return write_report(
            audit_dir,
            candidate_source="imported",
            dataset_revision=None,
            sealed_mapping_sha256=None,
            k=k,
            suites_dir=suites_dir,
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
    # Episode seconds only: model loading, serving checks and idle server time
    # are not measured, so this understates the GPU's cost (GPU_BASIS_KEY says so).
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
    write_report: ReportWriter | None = None,
    suites_dir: Path | None = None,
    sleep: Callable[[float], None] = time.sleep,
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
        write_report: Takes the audit folder and k (None for a draft suite),
            and returns the report it saved. Defaults to Audit's report writer,
            reading frozen suites from suites_dir.
        suites_dir: Where a named frozen suite's frozen/ folder is. None means
            Sandbox's suites/.
        sleep: Waits between comparison attempts after a model server error.
            Tests pass one that does not wait.

    Returns:
        One handler per state, for run_request and resume_run. The waiting
        states keep their stubs, which go where the person's decision leads.
    """
    saved_config = config.model_dump(mode="json")
    if write_report is None:

        def write_report(audit_dir: Path, k: int | None) -> Path:
            return _audit_report(audit_dir, k, suites_dir)

    def request(run: RunContext) -> Step:
        reasons = unsupported_config_reasons(config) + frozen_suite_reasons(
            config, target, suites_dir
        )
        if reasons:
            return Step(State.REJECTED, "config not supported: " + "; ".join(reasons), Usage())
        # k decides the flag, so it is saved with the run like the config is. A
        # resume with another run file cannot change it.
        outputs = {
            CONFIG_KEY: saved_config,
            SERVING_KEY: serving_snapshot(target),
            FLAG_K_KEY: target.flag_k,
        }
        return Step(State.CONFIGURED, "config given with the request", Usage(), outputs)

    def preflight_step(run: RunContext) -> Step:
        result = preflight(run.config, target, _next_preflight_path(runs_dir / run.run_id))
        outputs = {"preflight_version": result.preflight_version, "checks": result.checks}
        if not result.passed:
            return Step(
                State.BLOCKED, result.summary, None, outputs | {"retryable": result.retryable}
            )
        return Step(State.DATA, result.summary, None, outputs)

    def data(run: RunContext) -> Step:
        return Step(State.TRAINING, "existing adapter: no dataset to check", Usage())

    def training(run: RunContext) -> Step:
        adapter = run.config.candidate.adapter
        return Step(
            State.AUDIT_RUN, "existing adapter: nothing to train", Usage(), {"adapter": adapter}
        )

    def suite_check(run: RunContext) -> Step:
        if run.config.eval.suite is None:
            return Step(State.EVAL_DRAFT, "no suite named; the draft goes to a person", Usage())
        suite, digest = _load_frozen(run.config)
        outputs = {"suite_ref": suite.ref, "suite_frozen": True, "suite_file_sha256": digest}
        return Step(
            State.SUITE_FROZEN,
            f"frozen suite {suite.ref}, approved by {suite.approved_by} when it was frozen",
            Usage(),
            outputs,
        )

    def _load_frozen(config: RunConfig) -> tuple[Suite, str]:
        workflow = load_workflow(config.workflow)
        revision = config.eval.suite.split("@")[1]
        return load_frozen_suite_with_digest(
            workflow, load_seed_state(workflow), revision, *_dir(suites_dir)
        )

    def eval_draft(run: RunContext) -> Step:
        suite = load_draft_suite(run.config.workflow)
        outputs = {"suite_ref": suite.ref, "cases": len(suite.cases)}
        return Step(
            State.AWAITING_APPROVAL, f"draft suite {suite.ref} waits for a person", Usage(), outputs
        )

    def suite_frozen(run: RunContext) -> Step:
        if run.config.eval.suite is not None:
            outputs = run.outputs[State.SUITE_CHECK]
            return Step(State.AUDIT_RUN, f"frozen suite {outputs['suite_ref']}", Usage(), outputs)
        suite_ref = run.outputs[State.EVAL_DRAFT]["suite_ref"]
        outputs = {"suite_ref": suite_ref, "suite_frozen": False}
        return Step(
            State.AUDIT_RUN, "draft suite approved by a person; not frozen", Usage(), outputs
        )

    def audit_run(run: RunContext) -> Step:
        audit_dir = runs_dir / run.run_id / AUDIT_DIR
        attempts = target.max_audit_attempts
        try:
            comparison, used = retry_server_errors(
                lambda: _run_audit(run, audit_dir),
                attempts,
                target.audit_retry_wait_s,
                sleep,
                _SERVER_DOWN,
            )
        except ServerErrorLimitReached as exc:
            return server_error_limit_step(exc)
        except _SERVER_DOWN as exc:
            return server_unavailable_step(exc, attempts)
        outputs = {
            "run_dir": str(audit_dir),
            # Over 1 means the server failed and the comparison resumed. The GPU
            # time the failed requests used is not in the spend.
            "audit_attempts": used,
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
            GPU_BASIS_KEY: GPU_BASIS_EPISODE_SECONDS,
            "task_successes": {
                arm.settings.arm: sum(score.task_success for score in arm.scores)
                for arm in (comparison.base, comparison.candidate)
            },
        }
        usage = _audit_usage(comparison, target.gpu_usd_per_hour)
        return Step(State.INVESTIGATE, "both arms served, run and scored", usage, outputs)

    def _audit_suite(run: RunContext) -> tuple[Suite, str | None]:
        """The suite to audit, checked against what SUITE_FROZEN recorded."""
        recorded = run.outputs[State.SUITE_FROZEN]
        if not recorded["suite_frozen"]:
            suite = load_draft_suite(run.config.workflow)
            if suite.ref != recorded["suite_ref"]:
                raise ValueError(
                    f"the draft suite is {suite.ref} now, not {recorded['suite_ref']} as approved"
                )
            return suite, None
        suite, digest = _load_frozen(run.config)
        if digest != recorded["suite_file_sha256"]:
            raise ValueError(f"the frozen suite file for {suite.ref} changed since SUITE_CHECK")
        return suite, digest

    def _run_audit(run: RunContext, audit_dir: Path) -> Comparison:
        workflow = load_workflow(run.config.workflow)
        suite, digest = _audit_suite(run)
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
            max_server_errors_per_case=run.config.eval.max_server_errors_per_case,
            suite_file_sha256=digest,
        )

    def investigate(run: RunContext) -> Step:
        frozen = run.outputs[State.SUITE_FROZEN]["suite_frozen"]
        k = run.outputs[State.REQUEST][FLAG_K_KEY] if frozen else None
        path = write_report(Path(run.outputs[State.AUDIT_RUN]["run_dir"]), k)
        return Step(State.REPORT_READY, "report saved", Usage(), {"report_path": str(path)})

    def guarded(handler: Handler) -> Handler:
        """Fail the run before the handler works if the serving block was edited."""

        def check_then_run(run: RunContext) -> Step:
            problem = _serving_change(run, target)
            if problem is not None:
                return Step(State.FAILED, problem, Usage())
            return handler(run)

        return check_then_run

    handlers = stub_handlers()
    handlers[State.REQUEST] = request
    handlers.update(
        {
            State.PREFLIGHT: guarded(preflight_step),
            State.DATA: guarded(data),
            State.TRAINING: guarded(training),
            State.SUITE_CHECK: guarded(suite_check),
            State.EVAL_DRAFT: guarded(eval_draft),
            State.SUITE_FROZEN: guarded(suite_frozen),
            State.AUDIT_RUN: guarded(audit_run),
            State.INVESTIGATE: guarded(investigate),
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
    if not isinstance(data["serving"], dict):
        raise ValueError(f"{path}: 'serving' must be an object")
    serving = dict(data["serving"])
    if "client" in serving:
        raise ValueError("'client' cannot be set from a file")
    if not isinstance(serving.get("adapter_path"), str):
        raise ValueError(f"{path}: 'serving' needs adapter_path, the adapter's folder")
    serving["adapter_path"] = Path(serving["adapter_path"])
    try:
        target = ServingTarget(**serving)
    except TypeError as exc:
        raise ValueError(f"{path}: bad 'serving' fields: {exc}") from None
    return RunConfig.model_validate(data["config"]), target
