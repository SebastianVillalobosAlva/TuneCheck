"""The saved form of a frozen suite: the suite plus the environment it was approved against.

A suite's revision covers its cases only. The same revision could be run against
a different workflow config or seed state and mean a different test, so a frozen
file also records a hash of the workflow config and a hash of the seed state it
was approved against, and loading refuses a mismatch. The hashes sit in this
wrapper, not in the `Suite` contract, so the contract is unchanged.

Layout of a file in suites/frozen/:

    {"schema_version": 1, "workflow_hash": "...", "seed_state_hash": "...", "suite": {...}}

The hashes describe the environment, not the approval: like `approved_by`, they
are plain fields in a file, and git history (decision record 0004) is what shows
a person approved them. They stop an honest mistake (the workflow or seed changed
after the suite was frozen), not a person who edits the file and its hashes.
"""

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tunecheck.contracts import Suite, WorkflowConfig

_SHA256 = r"^[0-9a-f]{64}$"


class FrozenFile(BaseModel):
    """A frozen suite as saved: the suite and the hashes of its environment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    workflow_hash: str = Field(pattern=_SHA256)
    seed_state_hash: str = Field(pattern=_SHA256)
    suite: Suite


def _digest(value: Any) -> str:
    """SHA-256 of a value's canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def environment_hashes(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
) -> tuple[str, str]:
    """Hashes of the workflow config and the seed state, as 64 hex characters each.

    The config hash covers every field of the validated config, defaults
    included, so a new contract field changes it. That is deliberate: it forces a
    person to look at the frozen suites again.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.

    Returns:
        (workflow_hash, seed_state_hash).
    """
    return _digest(config.model_dump(mode="json")), _digest(seed_state)


def check_environment(
    frozen: FrozenFile,
    config: WorkflowConfig,
    seed_state: dict[str, Any],
) -> None:
    """Refuse a frozen suite whose environment is not the one it was approved against.

    Raises:
        ValueError: Naming which of the workflow config and the seed state changed.
    """
    workflow_hash, seed_hash = environment_hashes(config, seed_state)
    changed = []
    if workflow_hash != frozen.workflow_hash:
        changed.append("the workflow config")
    if seed_hash != frozen.seed_state_hash:
        changed.append("the seed state")
    if changed:
        raise ValueError(
            f"suite {frozen.suite.ref} was frozen against another version of "
            f"{' and '.join(changed)}; the same revision would now be a different test"
        )


def make_frozen_file(
    suite: Suite,
    config: WorkflowConfig,
    seed_state: dict[str, Any],
) -> FrozenFile:
    """Wrap a suite with the hashes of the environment it is being frozen against."""
    workflow_hash, seed_hash = environment_hashes(config, seed_state)
    return FrozenFile(workflow_hash=workflow_hash, seed_state_hash=seed_hash, suite=suite)


def parse_suite_file(
    text: str | bytes,
) -> Suite:
    """Read a saved suite: a bare suite (a draft) or a frozen file (its suite is returned).

    Raises:
        ValueError: If the text is not a valid suite or frozen file.
    """
    data = json.loads(text)
    if isinstance(data, dict) and "suite" in data:
        return FrozenFile.model_validate(data).suite
    return Suite.model_validate(data)
