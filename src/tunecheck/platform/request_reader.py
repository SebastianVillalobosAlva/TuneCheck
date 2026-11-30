"""The orchestrator's request side: read what a request names, and check it against the config.

Plan section 4 has the orchestrator turn the developer's request into a run
config at REQUEST. Decision 0009 makes Claude Code (or Codex) with our skill the
orchestrator the developer talks to, and the server audits the config in its run
file, which the person sees in preview_run and confirms (#161). So the request
cannot choose a config the person never saw. Instead, at REQUEST, code reads what
the request names and checks it against the config the run is about to use:

- a base model ("Qwen3-8B", "qwen3 4b", "Qwen/Qwen3-14B");
- a workflow id ("customer_support_v2": lowercase words joined by _, ending _v<n>);
- adapter or dataset refs (<owner>/<name>@<revision>);
- the thinking setting ("thinking off", "with thinking", "no thinking").

A request that names something the config does not hold ends the run in REJECTED
with the reason, before PREFLIGHT spends anything: a model the config does not
use, a model TuneCheck does not support, two different models or workflows, a
ref that is not the config's adapter or dataset, a ref pinned to a branch or
short hash, or another thinking setting. A request that names nothing is not
refused: the config holds every field. What the request named is saved with the
CONFIGURED move, so the record shows what was asked and what ran.

The rules are code, so their reasons can be read and they never invent a field.
They read words, so a request can name a model in a form they miss ("the eight
billion one"); that request is then checked on nothing, as before this existed.
Whether the candidate is trained or imported is not read: "fine-tune" and
"audit" are both used for either, so reading them would refuse legitimate
requests. TuneCheck does not certify that a request means what the rules read.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, get_args

from pydantic import ValidationError

from tunecheck.contracts import RunConfig
from tunecheck.contracts.run import SupportedBaseModel
from tunecheck.platform.handlers import CONFIG_KEY, Handler, RunContext, Step
from tunecheck.platform.states import State

logger = logging.getLogger(__name__)

# Bump when a rule changes, so runs read before and after can be told apart.
READER_VERSION: str = "1"
# The key the CONFIGURED (or REJECTED) move saves what the request named under.
REQUESTED_KEY = "requested"

SUPPORTED_MODELS: tuple[str, ...] = get_args(SupportedBaseModel)

# "Qwen3-8B", "qwen3 8b", "qwen3:8b", "Qwen/Qwen3-1.7B", "QWEN-3-14B": the size is group 1.
_MODEL = re.compile(r"\b(?:qwen/)?qwen[\s-]*3[\s:-]*(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)
# A workflow id: lowercase words joined by underscores, ending in _v<number>.
# The recipe ids (qlora_v1) have the same shape and are not workflows.
_WORKFLOW = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)*_v\d+\b")
# A test keeps this equal to CandidateConfig.recipe's choices.
RECIPE_IDS: frozenset[str] = frozenset({"qlora_v1"})
# A Hub ref: <owner>/<name>@<revision>. The revision is checked separately.
_REF = re.compile(r"\b([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)@([\w.-]+)")
_FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_THINKING_OFF = re.compile(
    r"\b(?:thinking\s*(?:mode\s*)?(?:off|disabled|false)|(?:no|without)\s+thinking)\b",
    re.IGNORECASE,
)
# "with thinking" is on unless a setting follows it ("with thinking off").
_THINKING_ON = re.compile(
    r"\b(?:thinking\s*(?:mode\s*)?(?:on|enabled|true)"
    r"|with\s+thinking(?!\s*(?:mode\s*)?(?:off|disabled|false)))\b",
    re.IGNORECASE,
)


def _model_name(
    size: str,
) -> str:
    """The Hub id for a Qwen3 size as written, such as "8" -> Qwen/Qwen3-8B."""
    return f"Qwen/Qwen3-{size.upper().removesuffix('.0')}B"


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
        models: Hub ids of the Qwen3 models named, in the order first named.
        workflows: Workflow ids named, in order.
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
) -> RequestedConfig:
    """Read the base model, workflow, refs and thinking setting a request names.

    Args:
        request: The developer's request, in their words.

    Returns:
        What it names; empty fields for what it does not.
    """
    models = dict.fromkeys(_model_name(size) for size in _MODEL.findall(request))
    workflows = dict.fromkeys(w for w in _WORKFLOW.findall(request) if w not in RECIPE_IDS)
    refs = dict.fromkeys(f"{repo}@{revision}" for repo, revision in _REF.findall(request))
    return RequestedConfig(
        models=tuple(models),
        workflows=tuple(workflows),
        refs=tuple(refs),
        thinking_mode=_thinking(request),
    )


def _model_problems(
    models: tuple[str, ...],
    config: RunConfig,
) -> list[str]:
    if len(models) > 1:
        return [f"the request names more than one model ({', '.join(models)}); name one"]
    if not models:
        return []
    [model] = models
    if model not in SUPPORTED_MODELS:
        return [f"{model} is not a supported model (supported: {', '.join(SUPPORTED_MODELS)})"]
    if model != config.base_model:
        return [f"the request names {model}, but this run audits {config.base_model}"]
    return []


def _ref_problems(
    refs: tuple[str, ...],
    config: RunConfig,
) -> list[str]:
    held = {config.candidate.adapter, config.candidate.dataset} - {None}
    problems = []
    for ref in refs:
        revision = ref.rsplit("@", 1)[1]
        if not _FULL_COMMIT.match(revision):
            problems.append(f"{ref} is not pinned to a full 40-character commit")
        elif ref not in held:
            problems.append(
                f"the request names {ref}, which is not this run's adapter or dataset "
                f"({', '.join(sorted(held))})"
            )
    return problems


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
    problems += _ref_problems(requested.refs, config)
    thinking = requested.thinking_mode
    if thinking is not None and thinking != config.thinking_mode:
        problems.append(
            f"the request asks for thinking {'on' if thinking else 'off'}, but this run pins it "
            f"{'on' if config.thinking_mode else 'off'}"
        )
    return problems


def read_then_check(
    handler: Handler,
    reader: Callable[[str], RequestedConfig] = read_request,
) -> Handler:
    """Wrap a REQUEST handler so the config it chooses is checked against the request.

    Args:
        handler: The REQUEST handler, which chooses the config.
        reader: Reads what a request names. Defaults to read_request.

    Returns:
        A handler that runs handler, then moves to REJECTED with every reason
        if the request names something the chosen config does not hold. A step
        that is not a move to CONFIGURED with a config passes through
        unchanged, so the graph still refuses a bad one. What the request named
        is added to the outputs either way.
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
        requested = reader(run.request)
        saved = {REQUESTED_KEY: requested.saved()}
        problems = check_request(requested, config)
        if problems:
            reason = "request and config disagree: " + "; ".join(problems)
            logger.info(f"run {run.run_id}: {reason}")
            return Step(State.REJECTED, reason, step.usage, saved)
        return Step(step.next_state, step.reason, step.usage, step.outputs | saved)

    return checked
