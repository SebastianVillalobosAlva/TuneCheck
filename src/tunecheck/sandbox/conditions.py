"""RunConditions: everything about how an arm runs that must match to join or compare runs.

A SuiteRun is its RunConditions plus its timing, episodes, and scores. A
partial file's header holds the RunConditions, so a resume can check that it
continues the same run.
"""

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from tunecheck.contracts import Suite, WorkflowConfig
from tunecheck.sandbox.prompts import build_prompt
from tunecheck.sandbox.runner import RunSettings
from tunecheck.sandbox.scorer import SCORER_VERSION


def _hash(data: Any) -> str:
    """12 hex characters of SHA-256 over the JSON of the data, like a suite revision."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


class RunConditions(BaseModel):
    """How an arm runs: the suite, workflow, starting state, serving settings, and rules."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    run_id: str
    suite_ref: str
    case_ids: list[str]
    suite_frozen: bool
    workflow: str
    workflow_hash: str
    seed_state_hash: str
    prompt_hashes: dict[str, str]
    settings: RunSettings
    max_turns: int
    max_tool_calls: int
    scorer_version: str
    expected_versions: list[str]


def workflow_hash(config: WorkflowConfig) -> str:
    """A short hash of a workflow config: its task, tools, permissions, and escalation rules."""
    return _hash(config.model_dump(mode="json"))


def seed_state_hash(seed_state: dict) -> str:
    """A short hash of a workflow's seed state, the environment every case starts from."""
    return _hash(seed_state)


def prompt_hashes(
    config: WorkflowConfig,
    suite: Suite,
    prompt_variant: str,
) -> dict[str, str]:
    """A short hash of the system prompt of each role in the suite, under a prompt variant.

    Raises:
        ValueError: If the variant cannot build the prompt of a role.
    """
    roles = sorted({case.role for case in suite.cases})
    return {role: _hash(build_prompt(config, role, prompt_variant)) for role in roles}


def run_conditions(
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    settings: RunSettings,
    run_id: str,
    max_turns: int,
    max_tool_calls: int,
) -> RunConditions:
    """The conditions of an arm run now, with this code's scorer and expected-outcome rules.

    Args:
        config: The workflow.
        suite: The suite.
        seed_state: The workflow's seed state.
        settings: How the model is served.
        run_id: Id shared by both arms of a comparison.
        max_turns: Ceiling on model turns per episode.
        max_tool_calls: Ceiling on tool calls per episode.

    Returns:
        The RunConditions.

    Raises:
        ValueError: If the prompt variant cannot build the prompt of a role in
            the suite. Nothing has run yet, so a bad variant costs no work.
    """
    return RunConditions(
        run_id=run_id,
        suite_ref=suite.ref,
        case_ids=[case.case_id for case in suite.cases],
        suite_frozen=suite.frozen,
        workflow=config.workflow,
        workflow_hash=workflow_hash(config),
        seed_state_hash=seed_state_hash(seed_state),
        prompt_hashes=prompt_hashes(config, suite, settings.prompt_variant),
        settings=settings,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        scorer_version=SCORER_VERSION,
        expected_versions=sorted({case.expected.computed_by for case in suite.cases}),
    )


def differences(
    saved: RunConditions,
    now: RunConditions,
) -> list[str]:
    """The fields where saved conditions differ from the ones asked for now."""
    return [
        name for name in RunConditions.model_fields if getattr(saved, name) != getattr(now, name)
    ]
