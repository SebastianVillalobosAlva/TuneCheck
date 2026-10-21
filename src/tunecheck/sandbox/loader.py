"""Load workflow configs and their seed states from `workflows/`."""

import json
from pathlib import Path
from typing import Any

import yaml

from tunecheck.contracts import WorkflowConfig

WORKFLOWS_DIR = Path(__file__).resolve().parents[3] / "workflows"


def load_workflow(
    name: str,
    workflows_dir: Path = WORKFLOWS_DIR,
) -> WorkflowConfig:
    """Load and validate `workflows/<name>.yaml`.

    Args:
        name: Workflow id, e.g. customer_support_v1.
        workflows_dir: Folder holding the configs.

    Returns:
        The validated config.
    """
    data = yaml.safe_load((workflows_dir / f"{name}.yaml").read_text())
    config = WorkflowConfig.model_validate(data)
    if config.workflow != name:
        raise ValueError(f"{name}.yaml declares workflow '{config.workflow}'")
    return config


def load_seed_state(
    config: WorkflowConfig,
    workflows_dir: Path = WORKFLOWS_DIR,
) -> dict[str, Any]:
    """Load the seed state file a workflow points to.

    Args:
        config: The workflow.
        workflows_dir: Folder holding the configs and the states/ folder.

    Returns:
        The seed state.
    """
    return json.loads((workflows_dir / config.initial_state).read_text())
