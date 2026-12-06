"""One request on a served model: the other sections' real code inside the states.

integration.py runs every state on fakes. This module plugs in the real code
each section has on main, so a run's numbers come from a model a vLLM server
answers for, Sandbox's engine, oracle and scorer, and Audit's report writer:

- PREFLIGHT runs Training's run_preflight against the base model's server. A
  blocked preflight ends the run in BLOCKED with every reason (hard rule 1). A
  preflight blocked only because the server could not be reached (Training marks
  it retryable) is run again first, with the same waits as AUDIT_RUN, up to
  serving.max_preflight_attempts calls; a preflight the model or the setup failed
  is never run again. Each attempt's report is kept, and PREFLIGHT saves
  preflight_attempts.
  Its episodes' tokens and seconds, priced like AUDIT_RUN's, are its spend,
  passed or blocked; unknown (never 0) if any case's count is missing.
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
  Before the first call, AUDIT_RUN estimates what the comparison will cost from the
  recorded benchmark (seconds per case at p95, times the GPU rate) and ends the run
  in FAILED, with the estimate in the reason, if the spend so far plus the estimate
  would cross the run's budget. With no GPU rate there is no estimate and no check.
- INVESTIGATE saves Audit's report beside the comparison. With an "agents"
  block in the run file (AgentsTarget), the auditor agent writes the findings
  on the agents' self-hosted model (decision 0009), and every call it makes is
  saved with its model, instance, seconds and tokens (agent_calls.py). Its
  tokens and GPU time are INVESTIGATE's spend. Without one, Audit's fake
  auditor writes them and INVESTIGATE spends nothing.
- EVAL_DRAFT, when the agents block sets eval_builder_cases, lets Sandbox's eval
  builder draft the suite on the agents' model (draft_suite). Code computes
  every expected outcome (hard rule 3); final-split families of the workflow's
  saved suites are blocked. Every call is saved like the auditor's, and its
  tokens and GPU time are EVAL_DRAFT's spend. The draft is saved as
  runs/<run_id>/eval_draft/suite.json and goes to a person at
  AWAITING_APPROVAL; AUDIT_RUN audits that file, checked against the approved
  ref, and INVESTIGATE's report is written on it. A draft with no accepted case
  ends the run in FAILED. Without eval_builder_cases, EVAL_DRAFT uses the
  hand-written draft as before.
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
- Without an "agents" block, the report is Audit's fake auditor's.
"""

import json
import logging
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import httpx

from tunecheck.contracts import RunConfig, Suite
from tunecheck.platform.agent_calls import AgentModel, RecordedAgentModel, calls_usage
from tunecheck.platform.cost_report import GPU_BASIS_EPISODE_SECONDS, GPU_BASIS_KEY
from tunecheck.platform.database import AgentCall, Usage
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
    check_expected,
    draft_suite,
    frozen_suite_revisions,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    workflow_suites,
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
# Audit episode seconds per case, both arms, at the benchmark's p95: 414.45 s for the
# 27-case frozen suite (benchmarks/README.md, the 2026-12-01 batch), rounded up. The
# figure also holds preflight and the report, so the estimate leans high. It is a
# default; a run file may set serving.audit_seconds_per_case.
AUDIT_SECONDS_PER_CASE_P95 = 15.4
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
        max_preflight_attempts: Most calls of preflight when it is blocked only
            because the server could not be reached. 1 means never retry.
        preflight_retry_wait_s: Seconds before the second preflight call, doubled
            before each later one, as for the audit.
        audit_seconds_per_case: Seconds of GPU time AUDIT_RUN expects per suite
            case, used to estimate its cost before it starts.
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
    max_preflight_attempts: int = MAX_AUDIT_ATTEMPTS
    preflight_retry_wait_s: float = AUDIT_RETRY_WAIT_S
    audit_seconds_per_case: float = AUDIT_SECONDS_PER_CASE_P95
    client: httpx.Client | None = None

    def __post_init__(self) -> None:
        problems = _target_problems(self)
        if problems:
            raise ValueError("bad serving target: " + "; ".join(problems))


def _auditor_from_env() -> AgentModel:
    """Audit's model for the auditor agent, from the TUNECHECK_AUDITOR_* settings in .env."""
    from tunecheck.audit import auditor_model_from_env

    return auditor_model_from_env()


# The pilot cap #155 settled on: a flagged candidate's audit has needed about
# 130,000 (#162), and a regressed audit on prompt v10 used 119,808 of 120,000.
AUDITOR_MAX_TOKENS = 150_000


def _builder_from_env() -> AgentModel:
    """Sandbox's eval builder model, from TUNECHECK_BUILDER_* (or TUNECHECK_AGENT_*) in .env."""
    from tunecheck.sandbox import builder_model_from_env

    return builder_model_from_env()


# The eval builder pilot's caps for a 25 to 27 case target (#208): 60 turns, 600,000 tokens.
EVAL_BUILDER_MAX_STEPS = 60
EVAL_BUILDER_MAX_TOKENS = 600_000
# Where EVAL_DRAFT saves the builder's draft: runs/<run_id>/eval_draft/suite.json.
EVAL_DRAFT_DIR = "eval_draft"
DRAFT_SUITE_FILE = "suite.json"


@dataclass(frozen=True)
class AgentsTarget:
    """The agents' self-hosted model (decision 0009), and the auditor's caps.

    The model, its revision and its server come from .env (Audit's
    TUNECHECK_AUDITOR_* settings), and the model names itself in every logged
    call. This says where it runs and what that costs.

    Attributes:
        instance: The machine that serves the agents' model, as logged with
            every call, such as "jetstream2-agents".
        gpu_usd_per_hour: What that instance costs. None if unknown; the
            agents' spend is then saved as unknown, not as zero.
        auditor_max_steps: Most model turns per audit.
        auditor_max_tokens: Most input plus output tokens per audit.
        auditor_model: Builds a fresh auditor model for each audit. Tests pass
            a scripted one; it cannot be set from a file.
        eval_builder_cases: The fewest accepted cases the eval builder drafts at
            EVAL_DRAFT. None (the default) keeps the hand-written draft suite.
        eval_builder_max_steps: Most model turns per draft.
        eval_builder_max_tokens: Most input plus output tokens per draft.
        eval_builder_model: Builds the eval builder's model. Tests pass a
            scripted one; it cannot be set from a file.
    """

    instance: str
    gpu_usd_per_hour: float | None = None
    auditor_max_steps: int = 20
    auditor_max_tokens: int = AUDITOR_MAX_TOKENS
    auditor_model: Callable[[], AgentModel] = _auditor_from_env
    eval_builder_cases: int | None = None
    eval_builder_max_steps: int = EVAL_BUILDER_MAX_STEPS
    eval_builder_max_tokens: int = EVAL_BUILDER_MAX_TOKENS
    eval_builder_model: Callable[[], AgentModel] = _builder_from_env

    def __post_init__(self) -> None:
        problems = []
        if not isinstance(self.instance, str) or not self.instance.strip():
            problems.append("instance must be non-empty text")
        rate = self.gpu_usd_per_hour
        if rate is not None and (not _is_number(rate) or rate < 0):
            problems.append(
                f"gpu_usd_per_hour must be None or a number of at least 0, got {rate!r}"
            )
        for name in (
            "auditor_max_steps",
            "auditor_max_tokens",
            "eval_builder_max_steps",
            "eval_builder_max_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                problems.append(f"{name} must be a whole number of at least 1, got {value!r}")
        cases = self.eval_builder_cases
        if cases is not None and (type(cases) is not int or cases < 1):
            problems.append(
                f"eval_builder_cases must be None or a whole number of at least 1, got {cases!r}"
            )
        if problems:
            raise ValueError("bad agents target: " + "; ".join(problems))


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
        "max_preflight_attempts",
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
    for name in ("audit_retry_wait_s", "preflight_retry_wait_s"):
        wait = getattr(target, name)
        if not _is_number(wait) or wait < 0:
            problems.append(f"{name} must be a number of at least 0, got {wait!r}")
    per_case = target.audit_seconds_per_case
    if not _is_number(per_case) or per_case <= 0:
        problems.append(f"audit_seconds_per_case must be a positive number, got {per_case!r}")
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
# Takes the audit folder, the auditor (None for Audit's fake auditor), k (None for a
# draft suite) and the eval builder's draft (None for any other suite), and returns the
# report's path and whether it was reused from an earlier attempt.
ReportWriter = Callable[[Path, Any, int | None, Suite | None], tuple[Path, bool]]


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
    auditor: Any,
    k: int | None,
    draft: Suite | None,
    suites_dir: Path | None = None,
) -> tuple[Path, bool]:
    """Audit's report for an imported adapter, reused if an earlier attempt saved it.

    auditor is an llm_auditor(...), or None for Audit's fake auditor. Audit's
    write_report refuses before running any auditor when a report is already
    there, so a reused report means no auditor ran in this attempt. draft is the
    eval builder's draft when the run used one; Audit checks it is the run's suite.

    Returns:
        The report's path, and True if it was reused rather than written now.
    """
    from tunecheck.audit import REPORT_FILE, load_report, write_report

    chosen = {} if auditor is None else {"auditor": auditor}
    try:
        path = write_report(
            audit_dir,
            candidate_source="imported",
            dataset_revision=None,
            sealed_mapping_sha256=None,
            k=k,
            suites_dir=suites_dir,
            draft_suite=draft,
            **chosen,
        )
    except FileExistsError:
        load_report(audit_dir)  # Raises if the saved report no longer loads.
        logger.info(f"{audit_dir}: reusing the report an earlier attempt saved")
        return audit_dir / REPORT_FILE, True
    return path, False


# INVESTIGATE's auditor_mode: which auditor the run was configured to use.
FAKE_AUDITOR_MODE = "fake"
AGENTS_AUDITOR_MODE = "agents' model"
# EVAL_DRAFT's eval_builder_mode: the hand-written draft, or the eval builder on
# the agents' model (AGENTS_AUDITOR_MODE).
HAND_WRITTEN_DRAFT = "hand-written"


def _builds_drafts(
    agents: "AgentsTarget | None",
) -> bool:
    """Whether EVAL_DRAFT runs the eval builder rather than load the hand-written draft."""
    return agents is not None and agents.eval_builder_cases is not None


def _builder_outputs(
    agents: "AgentsTarget | None",
) -> dict[str, Any]:
    """What EVAL_DRAFT saves about who drafts the suite: the mode, target and caps."""
    if agents is None or not _builds_drafts(agents):
        return {
            "eval_builder_mode": HAND_WRITTEN_DRAFT,
            "eval_builder_cases": None,
            "eval_builder_max_steps": None,
            "eval_builder_max_tokens": None,
        }
    return {
        "eval_builder_mode": AGENTS_AUDITOR_MODE,
        "eval_builder_cases": agents.eval_builder_cases,
        "eval_builder_max_steps": agents.eval_builder_max_steps,
        "eval_builder_max_tokens": agents.eval_builder_max_tokens,
    }


def _agents_outputs(
    agents: "AgentsTarget",
) -> dict[str, Any]:
    """What INVESTIGATE saves about the agents' setup: where it ran, its rate and caps."""
    return {
        "agents_instance": agents.instance,
        "agents_gpu_usd_per_hour": agents.gpu_usd_per_hour,
        "auditor_max_steps": agents.auditor_max_steps,
        "auditor_max_tokens": agents.auditor_max_tokens,
    }


def auditor_plan(
    agents: "AgentsTarget | None",
) -> dict[str, Any]:
    """Which auditor INVESTIGATE would run, for a person to see before a run starts.

    Args:
        agents: The run file's agents block, or None when it has none.

    Returns:
        "fake" with what that means when there is no agents block, else the
        agents' model with where it runs, its rate and the auditor's caps. Either
        way, who drafts a suite at EVAL_DRAFT (only when no frozen suite is named).
    """
    if agents is None:
        return {
            "auditor": FAKE_AUDITOR_MODE,
            "meaning": "the report restates the metrics and investigates nothing",
            **_builder_outputs(None),
        }
    return {"auditor": AGENTS_AUDITOR_MODE, **_agents_outputs(agents), **_builder_outputs(agents)}


def _check_agents_model(
    agents: "AgentsTarget",
) -> str:
    """Build the auditor's model once, so a missing or wrong setting stops the run now.

    Without this, a bad .env would surface only at INVESTIGATE, after the
    comparison was paid for and a person approved the suite.

    Returns:
        The configured model's name, saved at INVESTIGATE as auditor_configured_model.

    Raises:
        ValueError: If the model cannot be built from its settings.
    """
    return _model_name(agents.auditor_model, "the agents' model")


def _model_name(
    build: Callable[[], AgentModel],
    what: str,
) -> str:
    """Build one agent model and return its name, or say why it cannot be built."""
    try:
        model = build()
    except ValueError as exc:
        raise ValueError(f"{what} is not set up: {exc}") from None
    name = getattr(model, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{what} has no name to log, got {name!r}")
    return name


def _held_out_families(
    workflow: str,
    suites_dir: Path | None,
) -> set[str]:
    """Scenario families of the workflow's final cases, which a dev draft must not use."""
    suites = workflow_suites(workflow, *_dir(suites_dir))
    return {
        case.scenario_family for suite in suites for case in suite.cases if case.split == "final"
    }


def _write_draft(
    path: Path,
    suite: Suite,
) -> None:
    """Save the builder's draft as it came out. Mode "x" never overwrites one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(suite.model_dump_json(indent=2) + "\n")


def read_draft(
    path: Path,
    workflow: str,
) -> Suite:
    """Read a draft EVAL_DRAFT saved, and check it.

    Its revision must match its cases, it must be this workflow's, and its expected
    outcomes must be the ones code computes (hard rule 3).

    Raises:
        ValueError: If the file does not parse, its cases changed, it is another
            workflow's draft, or an expected outcome is not the one code computes.
    """
    suite = Suite.model_validate_json(path.read_text(encoding="utf-8"))
    suite.verify()
    if suite.workflow != workflow:
        raise ValueError(f"{path} is a draft of '{suite.workflow}', not '{workflow}'")
    config = load_workflow(workflow)
    check_expected(config, load_seed_state(config), suite)
    return suite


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


# Training's pilot writes this before an exception's message in report["errors"]
# (training/pilot.py, run_pilot). test_served_run drives a real crash, so a
# rewording fails a test rather than turning a lost case into known spend.
PILOT_CRASH_PREFIX: str = "pilot failed:"


def _is_token_count(
    value: Any,
) -> bool:
    """A whole number of at least 0, not a bool."""
    return type(value) is int and value >= 0


def _preflight_case_usage(
    case: Any,
) -> tuple[float, int, int] | None:
    """One pilot case's episode seconds and tokens, or None when any is unknown.

    Reads the counts the pilot saved on the case, which are None when the server's
    usage was incomplete. A server error or a refused case saves none.
    """
    if not isinstance(case, dict):
        return None
    seconds, tokens = case.get("elapsed_s"), (case.get("input_tokens"), case.get("output_tokens"))
    if isinstance(seconds, bool) or not isinstance(seconds, int | float):
        return None
    if not math.isfinite(seconds) or seconds < 0 or not all(_is_token_count(t) for t in tokens):
        return None
    return float(seconds), tokens[0], tokens[1]


def _no_case_started(
    report: dict[str, Any],
) -> bool:
    """Whether the pilot stopped before its case loop, so no episode ran.

    Preflight refuses an unsupported workflow with a report that has no cases at
    all, and the pilot takes its gpu_before reading just before the first case.
    """
    return "cases" not in report or "gpu_before" not in report


def _preflight_usage(
    report: Any,
    gpu_usd_per_hour: float | None,
) -> Usage | None:
    """Tokens and GPU cost of preflight's episodes, or None when any part is unknown.

    Counted like AUDIT_RUN: episode seconds times the hourly rate, so the serving
    and provenance checks before the first case are left out (a lower bound). A
    preflight that stopped before any case ran reports 0. A pilot that raised
    once its cases had started may have lost the case it was in, so its spend is
    unknown, as is one with any case whose counts are missing.
    """
    if gpu_usd_per_hour is None or not isinstance(report, dict):
        return None
    errors = report.get("errors")
    if not isinstance(errors, list):
        return None
    if _no_case_started(report):
        return Usage(gpu_usd=0.0) if not report.get("cases") else None
    crashed = any(isinstance(e, str) and e.startswith(PILOT_CRASH_PREFIX) for e in errors)
    cases = report["cases"]
    if crashed or not isinstance(cases, list):
        return None
    counted = [_preflight_case_usage(case) for case in cases]
    if any(c is None for c in counted):
        return None
    return Usage(
        gpu_usd=sum(c[0] for c in counted) / 3600 * gpu_usd_per_hour,
        input_tokens=sum(c[1] for c in counted),
        output_tokens=sum(c[2] for c in counted),
    )


def _next_preflight_path(
    run_dir: Path,
) -> Path:
    """A new file for each preflight attempt, so a retry keeps the earlier evidence."""
    run_dir.mkdir(parents=True, exist_ok=True)
    attempt = len(list(run_dir.glob("preflight-*.json"))) + 1
    return run_dir / f"preflight-{attempt}.json"


class _ServerBlockedPreflight(Exception):
    """A preflight blocked only because the server was out of reach, so it is retried."""

    def __init__(
        self,
        result: PreflightResult,
    ) -> None:
        super().__init__(result.summary)
        self.result = result


def _total_usage(
    parts: list[Usage | None],
) -> Usage | None:
    """The sum of several attempts' spend, or None when any attempt's is unknown."""
    if any(part is None for part in parts):
        return None
    known = [part for part in parts if part is not None]
    return Usage(
        gpu_usd=sum(part.gpu_usd for part in known),
        hosted_api_usd=sum(part.hosted_api_usd for part in known),
        input_tokens=sum(part.input_tokens for part in known),
        output_tokens=sum(part.output_tokens for part in known),
    )


def audit_cost_estimate(
    cases: int,
    seconds_per_case: float,
    gpu_usd_per_hour: float | None,
) -> float | None:
    """What the comparison is expected to cost in GPU dollars, or None with no GPU rate.

    Args:
        cases: Cases in the suite.
        seconds_per_case: Expected GPU seconds per case, both arms.
        gpu_usd_per_hour: The GPU's hourly rate, or None if unknown.

    Returns:
        cases * seconds_per_case priced at the rate: an estimate from the recorded
        benchmark, not a measurement of this run.
    """
    if gpu_usd_per_hour is None:
        return None
    return cases * seconds_per_case / 3600 * gpu_usd_per_hour


def _over_budget_step(
    run: RunContext,
    estimate_usd: float,
) -> Step | None:
    """The move to FAILED if the audit would cross the run's budget, else None."""
    budget = run.max_budget_usd
    if budget is None or run.spent_usd + estimate_usd <= budget:
        return None
    reason = (
        f"AUDIT_RUN not started: it is estimated to cost ${estimate_usd:.4f} "
        f"(from the recorded benchmark), and the run has spent ${run.spent_usd:.4f} of its "
        f"max_budget_usd={budget}. Nothing was run on the GPU. Raise the budget and start a "
        "new run"
    )
    outputs = {
        "failure_kind": "budget_estimate",
        "audit_estimate_usd": estimate_usd,
        "spent_usd": run.spent_usd,
        "max_budget_usd": budget,
    }
    logger.error(f"run {run.run_id}: {reason}")
    return Step(State.FAILED, reason, Usage(), outputs)


def served_run_handlers(
    config: RunConfig,
    target: ServingTarget,
    runs_dir: Path,
    preflight: Preflight = _training_preflight,
    build_arms: ArmsBuilder = _training_arms,
    write_report: ReportWriter | None = None,
    suites_dir: Path | None = None,
    sleep: Callable[[float], None] = time.sleep,
    agents: AgentsTarget | None = None,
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
        write_report: Takes the audit folder, the auditor (None for the fake
            auditor), k (None for a draft suite) and the eval builder's draft
            (None for any other suite), and returns the report it saved and
            whether it was reused. Defaults to Audit's report writer,
            reading frozen suites from suites_dir.
        suites_dir: Where a named frozen suite's frozen/ folder is. None means
            Sandbox's suites/.
        sleep: Waits between comparison attempts after a model server error.
            Tests pass one that does not wait.
        agents: The agents' model. If given, INVESTIGATE runs the auditor agent
            on it, and every call is saved in the run's database through
            RunContext.record_agent_call; if None, Audit's fake auditor writes
            the findings.

    Returns:
        One handler per state, for run_request and resume_run. The waiting
        states keep their stubs, which go where the person's decision leads.
    """
    # Which auditor INVESTIGATE runs, as configured, saved with its outputs so the cost
    # report and benchmarks can tell runs apart. The audit record's auditor_model is not
    # used for this: it names the fallback when the agent stops early.
    if agents is None:
        auditor_setup: dict[str, Any] = {"auditor_mode": FAKE_AUDITOR_MODE}
    else:
        auditor_setup = {
            "auditor_mode": AGENTS_AUDITOR_MODE,
            "auditor_configured_model": _check_agents_model(agents),
            **_agents_outputs(agents),
        }
    # Who drafts the suite at EVAL_DRAFT, checked now for the same reason as the auditor.
    builder_setup = _builder_outputs(agents)
    if agents is not None and _builds_drafts(agents):
        builder_setup |= {
            "eval_builder_configured_model": _model_name(
                agents.eval_builder_model, "the eval builder's model"
            ),
            "agents_instance": agents.instance,
            "agents_gpu_usd_per_hour": agents.gpu_usd_per_hour,
        }
    saved_config = config.model_dump(mode="json")
    if write_report is None:

        def write_report(
            audit_dir: Path,
            auditor: Any,
            k: int | None,
            draft: Suite | None,
        ) -> tuple[Path, bool]:
            return _audit_report(audit_dir, auditor, k, draft, suites_dir)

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
        results: list[PreflightResult] = []

        def attempt() -> PreflightResult:
            result = preflight(run.config, target, _next_preflight_path(runs_dir / run.run_id))
            results.append(result)
            if not result.passed and result.retryable:
                raise _ServerBlockedPreflight(result)
            return result

        try:
            result, used = retry_server_errors(
                attempt,
                target.max_preflight_attempts,
                target.preflight_retry_wait_s,
                sleep,
                (_ServerBlockedPreflight,),
            )
        except _ServerBlockedPreflight as exc:
            result, used = exc.result, len(results)
        outputs = {
            "preflight_version": result.preflight_version,
            "checks": result.checks,
            "preflight_attempts": used,
            GPU_BASIS_KEY: GPU_BASIS_EPISODE_SECONDS,
        }
        usage = _total_usage([_preflight_usage(r.report, target.gpu_usd_per_hour) for r in results])
        if not result.passed:
            return Step(
                State.BLOCKED, result.summary, usage, outputs | {"retryable": result.retryable}
            )
        return Step(State.DATA, result.summary, usage, outputs)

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
        if agents is not None and _builds_drafts(agents):
            return _builder_draft(run, agents)
        suite = load_draft_suite(run.config.workflow)
        outputs = {"suite_ref": suite.ref, "cases": len(suite.cases), **builder_setup}
        return Step(
            State.AWAITING_APPROVAL, f"draft suite {suite.ref} waits for a person", Usage(), outputs
        )

    def _builder_draft(run: RunContext, agents: AgentsTarget) -> Step:
        path = runs_dir / run.run_id / EVAL_DRAFT_DIR / DRAFT_SUITE_FILE
        if path.exists():
            return _reused_draft(run, path)
        record_call = run.record_agent_call
        if record_call is None:
            raise ValueError("the eval builder needs RunContext.record_agent_call")
        calls: list[AgentCall] = []

        def save(call: AgentCall) -> None:
            record_call(call)  # Saved first: a call is never counted that was not logged.
            calls.append(call)

        try:
            model = RecordedAgentModel(
                agents.eval_builder_model(),
                save=save,
                run_id=run.run_id,
                state=State.EVAL_DRAFT,
                agent="eval_builder",
                instance=agents.instance,
            )
            workflow = load_workflow(run.config.workflow)
            draft = draft_suite(
                workflow,
                load_seed_state(workflow),
                model,
                target_cases=agents.eval_builder_cases,
                max_steps=agents.eval_builder_max_steps,
                max_tokens=agents.eval_builder_max_tokens,
                blocked_families=_held_out_families(workflow.workflow, suites_dir),
            )
            if draft.suite is not None:
                _write_draft(path, draft.suite)
        except Exception as exc:
            # Failed here, not in the graph, so the calls' known spend is kept.
            logger.exception(f"run {run.run_id}: EVAL_DRAFT failed after {len(calls)} calls")
            outputs = {"agent_calls": len(calls), **builder_setup}
            reason = (
                f"EVAL_DRAFT failed after {len(calls)} agent calls: {type(exc).__name__}: {exc}"
            )
            return Step(State.FAILED, reason, calls_usage(calls, agents.gpu_usd_per_hour), outputs)
        return _drafted_step(draft, path, calls, agents)

    def _drafted_step(draft: Any, path: Path, calls: list[AgentCall], agents: AgentsTarget) -> Step:
        usage = calls_usage(calls, agents.gpu_usd_per_hour)
        outputs: dict[str, Any] = {
            "agent_calls": len(calls),
            "drafted_by": draft.drafted_by,
            "builder_completed": draft.completed,
            "builder_stop_reason": draft.stop_reason,
            "builder_steps": draft.steps,
            "proposals": draft.proposals,
            "refused_proposals": draft.refused_proposals,
            **builder_setup,
        }
        if draft.suite is None:
            reason = f"the eval builder accepted no case: {draft.stop_reason}"
            return Step(State.FAILED, reason, usage, outputs)
        outputs |= {
            "suite_ref": draft.suite.ref,
            "cases": len(draft.suite.cases),
            "case_kinds": dict(sorted(Counter(draft.kinds.values()).items())),
            "draft_path": str(path),
            "draft_reused": False,
        }
        how = "finished" if draft.completed else f"stopped early: {draft.stop_reason}"
        reason = (
            f"eval builder draft {draft.suite.ref} ({len(draft.suite.cases)} cases, {how}) "
            f"waits for a person; read {path} before approving"
        )
        return Step(State.AWAITING_APPROVAL, reason, usage, outputs)

    def _reused_draft(run: RunContext, path: Path) -> Step:
        """EVAL_DRAFT when an earlier attempt already saved the draft: no model call now."""
        suite = read_draft(path, run.config.workflow)
        outputs = {
            "suite_ref": suite.ref,
            "cases": len(suite.cases),
            "draft_path": str(path),
            "draft_reused": True,
            "agent_calls": 0,
            **builder_setup,
        }
        reason = (
            f"eval builder draft {suite.ref} reused from an earlier attempt; no builder call "
            f"in this attempt, and whether the earlier attempt's spend was saved is unknown; "
            f"read {path} before approving"
        )
        return Step(State.AWAITING_APPROVAL, reason, None, outputs)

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
        suite, _ = _audit_suite(run)
        estimate = audit_cost_estimate(
            len(suite.cases), target.audit_seconds_per_case, target.gpu_usd_per_hour
        )
        if estimate is not None:
            refused = _over_budget_step(run, estimate)
            if refused is not None:
                return refused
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
            # None with no GPU rate: nothing could be estimated or checked.
            "audit_estimate_usd": estimate,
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
            drafted = run.outputs.get(State.EVAL_DRAFT, {}).get("draft_path")
            if drafted is not None:
                suite = read_draft(Path(drafted), run.config.workflow)
            else:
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

    def _builder_suite(run: RunContext) -> Suite | None:
        """The eval builder's draft this run audited, or None if it used another suite."""
        if run.outputs.get(State.EVAL_DRAFT, {}).get("draft_path") is None:
            return None
        return _audit_suite(run)[0]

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
        audit_dir = Path(run.outputs[State.AUDIT_RUN]["run_dir"])
        frozen = run.outputs.get(State.SUITE_FROZEN, {}).get("suite_frozen", False)
        k = run.outputs[State.REQUEST][FLAG_K_KEY] if frozen else None
        if agents is None:
            path, reused = write_report(audit_dir, None, k, _builder_suite(run))
            reason = "report reused from an earlier attempt" if reused else "report saved"
            outputs = {"report_path": str(path), "report_reused": reused, **auditor_setup}
            return Step(State.REPORT_READY, reason, Usage(), outputs)  # The fake spends nothing.
        return _agent_audit(run, audit_dir, agents, k)

    def _agent_audit(
        run: RunContext,
        audit_dir: Path,
        agents: AgentsTarget,
        k: int | None,
    ) -> Step:
        from tunecheck.audit import llm_auditor, load_audit_run

        record_call = run.record_agent_call
        if record_call is None:
            raise ValueError("the auditor agent needs RunContext.record_agent_call")
        calls: list[AgentCall] = []

        def save(call: AgentCall) -> None:
            record_call(call)  # Saved first: a call is never counted that was not logged.
            calls.append(call)

        def model_for() -> RecordedAgentModel:
            return RecordedAgentModel(
                agents.auditor_model(),
                save=save,
                run_id=run.run_id,
                state=State.INVESTIGATE,
                agent="auditor",
                instance=agents.instance,
            )

        auditor = llm_auditor(
            model_for, max_steps=agents.auditor_max_steps, max_tokens=agents.auditor_max_tokens
        )
        try:
            path, reused = write_report(audit_dir, auditor, k, _builder_suite(run))
            if reused:
                return _reused_step(path, audit_dir, agents, len(calls))
            record = load_audit_run(audit_dir)
        except Exception as exc:
            # Failed here, not in the graph, so the calls' known spend is kept: the
            # graph would save a crash's spend as unknown even when every call reported.
            logger.exception(f"run {run.run_id}: INVESTIGATE failed after {len(calls)} calls")
            outputs = {"agent_calls": len(calls), **auditor_setup}
            reason = (
                f"INVESTIGATE failed after {len(calls)} agent calls: {type(exc).__name__}: {exc}"
            )
            return Step(State.FAILED, reason, calls_usage(calls, agents.gpu_usd_per_hour), outputs)
        outputs = {
            "report_path": str(path),
            "report_reused": False,
            "auditor": record.auditor,
            "auditor_model": record.auditor_model,
            "auditor_completed": record.completed,
            "auditor_stop_reason": record.stop_reason,
            "agent_calls": len(calls),
            **auditor_setup,
        }
        reason = "report saved; auditor agent " + (
            "finished" if record.completed else f"stopped: {record.stop_reason}"
        )
        usage = calls_usage(calls, agents.gpu_usd_per_hour)
        return Step(State.REPORT_READY, reason, usage, outputs)

    def _reused_step(path: Path, audit_dir: Path, agents: AgentsTarget, calls: int) -> Step:
        """INVESTIGATE when an earlier attempt already saved the report.

        No auditor ran now. Whether the earlier attempt's spend was saved depends
        on where it stopped, so this attempt's spend is unknown, not 0. The saved
        audit record is read if it is there, but a missing one does not fail it.
        """
        from tunecheck.audit import load_audit_run

        outputs: dict[str, Any] = {
            "report_path": str(path),
            "report_reused": True,
            "agent_calls": calls,
            **auditor_setup,
        }
        try:
            record = load_audit_run(audit_dir)
        except (OSError, ValueError) as exc:
            outputs |= {"auditor": None, "audit_run_problem": f"{type(exc).__name__}: {exc}"}
        else:
            outputs |= {
                "auditor": record.auditor,
                "auditor_model": record.auditor_model,
                "auditor_completed": record.completed,
                "auditor_stop_reason": record.stop_reason,
            }
        reason = (
            f"report reused from an earlier attempt (written by the {outputs['auditor']} "
            "auditor); no auditor call in this attempt, and whether the earlier attempt's "
            "spend was saved is unknown"
        )
        return Step(State.REPORT_READY, reason, None, outputs)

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
    and optionally "agents" (see load_agents_target), for example:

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
    keys = set(data) if isinstance(data, dict) else set()
    if not {"config", "serving"} <= keys <= {"config", "serving", "agents"}:
        raise ValueError(f"{path} must hold 'config' and 'serving', and may hold 'agents'")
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


def load_agents_target(
    path: Path,
) -> AgentsTarget | None:
    """Read the agents' model block from a served run's file, if it has one.

    For example: "agents": {"instance": "jetstream2-agents", "gpu_usd_per_hour": 0.0}.
    The model and its server come from .env (Audit's TUNECHECK_AUDITOR_* settings).

    Args:
        path: The same JSON file load_served_run reads.

    Returns:
        The AgentsTarget, or None if the file has no "agents" block (the fake
        auditor then writes the findings).

    Raises:
        ValueError: If the block is not an object or a field is wrong.
    """
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or "agents" not in data:
        return None
    block = data["agents"]
    if not isinstance(block, dict):
        raise ValueError(f"{path}: 'agents' must be an object")
    for name in ("auditor_model", "eval_builder_model"):
        if name in block:
            raise ValueError(f"'{name}' cannot be set from a file; it comes from .env")
    try:
        return AgentsTarget(**block)
    except TypeError as exc:
        raise ValueError(f"{path}: bad 'agents' fields: {exc}") from None
