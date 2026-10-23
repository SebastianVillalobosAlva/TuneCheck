"""Load workflow configs and their seed states from `workflows/`."""

import json
from pathlib import Path
from typing import Any

import yaml

from tunecheck.contracts import WorkflowConfig

WORKFLOWS_DIR = Path(__file__).resolve().parents[3] / "workflows"


class _StrictLoader(yaml.SafeLoader):
    """A safe YAML loader that rejects a key repeated in one mapping.

    PyYAML keeps the last value of a repeated key without a warning, so a
    copy-paste slip in a config or drafts file would silently drop data.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        repeated = sorted({str(k) for k in keys if keys.count(k) > 1})
        if repeated:
            raise ValueError(f"repeated YAML keys {repeated} {node.start_mark}")
        return super().construct_mapping(node, deep=deep)


def load_yaml(text: str) -> Any:
    """Parse YAML safely, rejecting repeated keys.

    Args:
        text: The YAML document.

    Returns:
        The parsed data.
    """
    return yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - a SafeLoader subclass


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
    data = load_yaml((workflows_dir / f"{name}.yaml").read_text(encoding="utf-8"))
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
    return json.loads((workflows_dir / config.initial_state).read_text(encoding="utf-8"))
