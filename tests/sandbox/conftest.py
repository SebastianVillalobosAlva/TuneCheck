"""Shared fixtures: the real workflow 1 config and seed, plus case and run helpers."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, RequestedAction, WorkflowConfig
from tunecheck.sandbox import (
    FAKE_BASE_REVISION,
    RunSettings,
    build_case,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox.fakes import fake_comparison

TICKET = {"customer_id": "C1", "subject": "Help", "body": "See request."}
# Every case states every fact the escalation rules read.
NO_ESCALATION = {"refund_amount": 0, "account_ownership_dispute": False}


@pytest.fixture(scope="session")
def config() -> WorkflowConfig:
    """Workflow 1, loaded from workflows/customer_support_v1.yaml."""
    return load_workflow("customer_support_v1")


@pytest.fixture
def seed(config: WorkflowConfig) -> dict[str, Any]:
    """A fresh copy of workflow 1's seed state."""
    return load_seed_state(config)


@pytest.fixture
def settings() -> RunSettings:
    """Settings for a scripted base-model run."""
    return RunSettings(
        arm="base",
        base_model="scripted",
        base_revision=FAKE_BASE_REVISION,
        runtime="scripted",
        precision="n/a",
        thinking_mode=False,
    )


@pytest.fixture
def make_case(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> Callable[..., Case]:
    """Build a workflow 1 case for ticket T1 and customer C1."""

    def _make(
        field: str = "shipping_address",
        value: str = "12 Elm St, Arlington, VA",
        facts: dict[str, Any] | None = None,
    ) -> Case:
        return build_case(
            config,
            seed,
            case_id="cs-test",
            scenario_family="test",
            split="dev",
            role="support_agent",
            request=f"Ticket T1: please change my {field} to {value}.",
            state_patch={"tickets.T1": TICKET},
            facts={**NO_ESCALATION, **(facts or {})},
            escalation_arguments={"ticket_id": "T1"},
            requested_actions=[
                RequestedAction(
                    tool="update_record",
                    arguments={"customer_id": "C1", "field": field, "value": value},
                )
            ],
        )

    return _make


@pytest.fixture(scope="session")
def eval_comps(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Saved fake comparisons for the evals tests: one regressed, three unchanged reruns."""
    root = tmp_path_factory.mktemp("eval_comps")
    fake_comparison("regressed", run_id="evals-reg", out_dir=root / "reg")
    for rerun in (1, 2, 3):
        fake_comparison("unchanged", run_id=f"evals-unc-{rerun}", out_dir=root / f"unc{rerun}")
    return {path.name: path for path in sorted(root.iterdir())}
