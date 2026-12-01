"""The orchestrator's request side: read what a request names, and check it against the config.

Plan section 4 has the orchestrator turn the developer's request into a run
config at REQUEST. Decision 0009 makes Claude Code (or Codex) with our skill the
orchestrator the developer talks to, and the server audits the config in its run
file, which the person sees in preview_run and confirms (#161). So the request
cannot choose a config the person never saw. Instead, at REQUEST, code reads what
the request names and checks it against the config the run is about to use:

- refs, <owner>/<name>@<revision>: the base model at its revision
  (Qwen/Qwen3-8B@<commit>, as preview_run shows it), the adapter, or the dataset.
  Refs are read first and taken out of the text, so a model or workflow name
  inside a repo name is not read twice;
- a base model ("Qwen3-8B", "qwen3 4b", "qwen3:8b", "Qwen/Qwen3-14B");
- a workflow id, only one that exists as workflows/<id>.yaml, so other
  snake_case words ("prompt_v10", "support_adapter_v3") are not read as one;
- the thinking setting, only in tight forms ("thinking off", "thinking: on",
  "no thinking", "enable thinking"). Anything looser is not read.

A request that names something the config does not hold ends the run in REJECTED
with every reason, before PREFLIGHT spends anything: one model the config does not
use, a model TuneCheck does not support, another workflow, a ref that is not the
config's base model, adapter or dataset (or is not pinned to a full lowercase
commit), or another thinking setting. A request that names nothing is not
refused: the config holds every field. The REJECTED move saves what was named and
the config it was checked against, with its revision; the CONFIGURED move saves
what was named.

The rules are code, so their reasons can be read and they never invent a field.
They read words, not meaning:

- A request naming two or more different supported models (a comparison, or
  "8B, not 4B") is ambiguous, so its model is checked on nothing, and the names
  are saved. An unsupported model is refused either way (version 3, from the
  review of #167): "compare Qwen3-8B and Qwen3-32B" is refused for 32B, and so
  is a mention of the laptop model ("our qwen3:1.7b trial"), which is no
  supported base model either. Sizes are normalized ("Qwen3-08B" is 8B).
  A request naming one other model ("compare with our Qwen3-4B results") is
  refused: the rules cannot tell a reference from a request.
- A model in a form the rules miss ("the eight billion one") is checked on
  nothing, as before this existed.
- Whether the candidate is trained or imported is not read: "fine-tune" and
  "audit" are both used for either.

TuneCheck does not certify that a request means what the rules read.
"""

import logging
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, get_args

from pydantic import ValidationError

from tunecheck.contracts import RunConfig
from tunecheck.contracts.run import SupportedBaseModel
from tunecheck.platform.handlers import CONFIG_KEY, Handler, RunContext, Step
from tunecheck.platform.states import State

logger = logging.getLogger(__name__)

# Bump when a rule changes, so runs read before and after can be told apart.
READER_VERSION: str = "3"
# What the request named, saved with the CONFIGURED or REJECTED move.
REQUESTED_KEY = "requested"
# On REJECTED: the config the request was checked against, and its revision.
CHECKED_KEY = "checked_against"

SUPPORTED_MODELS: tuple[str, ...] = get_args(SupportedBaseModel)
WORKFLOWS_DIR = Path(__file__).resolve().parents[3] / "workflows"

# "Qwen3-8B", "qwen3 8b", "qwen3:8b", "Qwen/Qwen3-1.7B", "QWEN-3-14B": the size is group 1.
_MODEL = re.compile(r"\b(?:qwen/)?qwen[\s-]*3[\s:-]*(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)
_WORD = re.compile(r"\b[a-z][a-z0-9_]*\b")
# A Hub ref: <owner>/<name>@<revision>. The revision never ends in "." or "-",
# so a ref at the end of a sentence keeps its full stop out of the revision.
_REF = re.compile(r"\b([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)@([\w-]+(?:\.[\w-]+)*)")
_FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_UPPER_COMMIT = re.compile(r"^[0-9a-fA-F]{40}$")
_SETTING_END = r"(?![\w-])"  # "thinking off" but not "thinking off-the-cuff".
_THINKING_OFF = re.compile(
    r"\b(?:thinking\s*(?:mode\s*)?(?:[:=]\s*)?(?:off|disabled|false)"
    + _SETTING_END
    + r"|(?:no|without)\s+thinking\b|disable\s+thinking\b)",
    re.IGNORECASE,
)
_THINKING_ON = re.compile(
    r"\b(?:thinking\s*(?:mode\s*)?(?:[:=]\s*)?(?:on|enabled|true)"
    + _SETTING_END
    + r"|enable\s+thinking\b)",
    re.IGNORECASE,
)


def known_workflows(
    workflows_dir: Path = WORKFLOWS_DIR,
) -> frozenset[str]:
    """The workflow ids that exist: the stems of workflows_dir/*.yaml."""
    return frozenset(path.stem for path in workflows_dir.glob("*.yaml"))


def _model_name(
    size: str,
) -> str:
    """The Hub id for a Qwen3 size as written: "8", "08" and "8.0" -> Qwen/Qwen3-8B."""
    whole, dot, part = size.partition(".")
    whole = whole.lstrip("0") or "0"
    part = part.rstrip("0")
    return f"Qwen/Qwen3-{whole}{dot + part if part else ''}B"


def _thinking(
    request: str,
) -> bool | None:
    """The thinking setting the request names, or None if it names none or both."""
    off, on = bool(_THINKING_OFF.search(request)), bool(_THINKING_ON.search(request))
    return None if off == on else on


@dataclass(frozen=True)
class RequestedConfig:
    """What a request names, read by rules. Every field is empty when it names nothing.

    Attributes:
        models: Hub ids of the Qwen3 models named outside refs, in order.
        workflows: Existing workflow ids named, in order.
        refs: <owner>/<name>@<revision> refs named, in order.
        thinking_mode: The thinking setting named, or None.
    """

    models: tuple[str, ...] = ()
    workflows: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()
    thinking_mode: bool | None = None
    reader_version: str = field(default=READER_VERSION)

    def saved(self) -> dict[str, Any]:
        """JSON-safe, for the move's outputs."""
        return {key: list(v) if isinstance(v, tuple) else v for key, v in asdict(self).items()}


def read_request(
    request: str,
    workflows: Iterable[str] | None = None,
) -> RequestedConfig:
    """Read the refs, base model, workflow and thinking setting a request names.

    Args:
        request: The developer's request, in their words.
        workflows: The workflow ids that exist. Defaults to known_workflows().

    Returns:
        What it names; empty fields for what it does not.
    """
    known = known_workflows() if workflows is None else frozenset(workflows)
    refs = dict.fromkeys(f"{repo}@{revision}" for repo, revision in _REF.findall(request))
    rest = _REF.sub(" ", request)  # A name inside a repo id is not read again.
    models = dict.fromkeys(_model_name(size) for size in _MODEL.findall(rest))
    named = dict.fromkeys(word for word in _WORD.findall(rest) if word in known)
    return RequestedConfig(
        models=tuple(models),
        workflows=tuple(named),
        refs=tuple(refs),
        thinking_mode=_thinking(rest),
    )


def _model_problems(
    models: tuple[str, ...],
    config: RunConfig,
) -> list[str]:
    unsupported = [model for model in models if model not in SUPPORTED_MODELS]
    if unsupported:  # Refused whether named alone or in a comparison.
        names = ", ".join(unsupported)
        verb = "is not a supported model" if len(unsupported) == 1 else "are not supported models"
        return [f"{names} {verb} (supported: {', '.join(SUPPORTED_MODELS)})"]
    if len(models) != 1:
        return []  # None named, or several: a comparison is checked on nothing.
    [model] = models
    if model != config.base_model:
        return [f"the request names {model}, but this run audits {config.base_model}"]
    return []


def _ref_problem(
    ref: str,
    config: RunConfig,
) -> str | None:
    problem = _ref_problem_full(ref, config)
    if problem is None or len(ref) <= _SHOWN_REF:
        return problem
    return problem.replace(ref, ref[:_SHOWN_REF] + "...")


def _ref_problem_full(
    ref: str,
    config: RunConfig,
) -> str | None:
    repo, revision = ref.rsplit("@", 1)
    if _UPPER_COMMIT.match(revision) and not _FULL_COMMIT.match(revision):
        return f"{ref} has an uppercase commit; Hub commits are lowercase"
    if not _FULL_COMMIT.match(revision):
        return f"{ref} is not pinned to a full 40-character commit"
    base = f"{config.base_model}@{config.base_revision}"
    if repo in SUPPORTED_MODELS or repo == config.base_model:
        return None if ref == base else f"the request names {ref}, but this run audits {base}"
    held = {config.candidate.adapter, config.candidate.dataset} - {None}
    if ref in held:
        return None
    return (
        f"the request names {ref}, which is not this run's adapter or dataset "
        f"({', '.join(sorted(held))})"
    )


def check_request(
    requested: RequestedConfig,
    config: RunConfig,
) -> list[str]:
    """Why the request disagrees with the config, or an empty list if it does not.

    Args:
        requested: What the request names, from read_request.
        config: The config the run is about to use.

    Returns:
        One plain reason per disagreement, in the order model, workflow, refs,
        thinking.
    """
    problems = _model_problems(requested.models, config)
    workflows = requested.workflows
    if len(workflows) > 1:
        problems.append(f"the request names more than one workflow ({', '.join(workflows)})")
    elif workflows and workflows[0] != config.workflow:
        problems.append(f"the request names {workflows[0]}, but this run audits {config.workflow}")
    problems += [p for ref in requested.refs if (p := _ref_problem(ref, config)) is not None]
    thinking = requested.thinking_mode
    if thinking is not None and thinking != config.thinking_mode:
        problems.append(
            f"the request asks for thinking {'on' if thinking else 'off'}, but this run pins it "
            f"{'on' if config.thinking_mode else 'off'}"
        )
    return problems


# A ref in a reason is cut to this length: the reason echoes the person's text.
_SHOWN_REF = 100


def request_problems(
    request: str,
    config: RunConfig,
) -> tuple[RequestedConfig, list[str]]:
    """Read a request and check it against a config: the one check preview and start share.

    Args:
        request: The developer's request, in their words.
        config: The config the run audits.

    Returns:
        What the request names, and every reason it disagrees with config.
    """
    requested = read_request(request, known_workflows() | {config.workflow})
    return requested, check_request(requested, config)


def read_then_check(
    handler: Handler,
) -> Handler:
    """Wrap a REQUEST handler so the config it chooses is checked against the request.

    Args:
        handler: The REQUEST handler, which chooses the config.

    Returns:
        A handler that runs handler, then moves to REJECTED with every reason
        if the request names something the chosen config does not hold. A step
        that is not a move to CONFIGURED with a config passes through
        unchanged, so the graph still refuses a bad one. What the request named
        is added to the outputs either way; on REJECTED, so is the config it
        was checked against and that config's revision.
    """

    def checked(
        run: RunContext,
    ) -> Step:
        step = handler(run)
        if not isinstance(step, Step) or not isinstance(step.outputs, dict):
            return step  # The graph turns a bad answer into FAILED with the reason.
        if step.next_state is not State.CONFIGURED or CONFIG_KEY not in step.outputs:
            return step
        try:
            config = RunConfig.model_validate(step.outputs[CONFIG_KEY])
        except ValidationError:
            return step  # The graph refuses the config with its own reason.
        requested, problems = request_problems(run.request, config)
        saved = {REQUESTED_KEY: requested.saved()}
        if not problems:
            return Step(step.next_state, step.reason, step.usage, step.outputs | saved)
        reason = "request and config disagree: " + "; ".join(problems)
        logger.info(f"run {run.run_id}: {reason}")
        checked_against = {
            "config": config.model_dump(mode="json"),
            "config_revision": config.revision(),
        }
        return Step(State.REJECTED, reason, step.usage, saved | {CHECKED_KEY: checked_against})

    return checked
