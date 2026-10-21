"""Build a workflow's suite from hand-written case drafts.

A person writes the drafts (suites/drafts/<workflow>.yaml): the ticket, the
facts, and what the ticket asks for. This module turns each draft into a Case
whose expected outcome is computed by code, and writes an unfrozen suite whose
revision is a hash of its cases. Freezing, with a human approval, comes later.

Run it:
    uv run python -m tunecheck.sandbox.suites customer_support_v1
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from tunecheck.contracts import Case, RequestedAction, Split, Suite, WorkflowConfig
from tunecheck.sandbox.expected import build_case
from tunecheck.sandbox.loader import WORKFLOWS_DIR, load_seed_state, load_workflow

logger = logging.getLogger(__name__)

SUITES_DIR = WORKFLOWS_DIR.parent / "suites"
DEFAULT_FACTS = {"refund_amount": 0, "account_ownership_dispute": False}


class CaseDraft(BaseModel):
    """One hand-written case, before code computes its expected outcome."""

    model_config = ConfigDict(extra="forbid")

    id: str
    family: str
    customer: str
    subject: str
    body: str
    facts: dict[str, Any] = Field(default_factory=dict)
    requested: list[RequestedAction] = Field(default_factory=list)


class DraftFile(BaseModel):
    """A drafts file: shared settings plus the cases."""

    model_config = ConfigDict(extra="forbid")

    workflow: str
    role: str
    split: Split
    cases: list[CaseDraft] = Field(min_length=1)


def _ticket_id(case_id: str) -> str:
    """Ticket id for a case, e.g. cs-007 becomes T007."""
    return "T" + case_id.split("-")[-1]


def _case_from_draft(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    drafts: DraftFile,
    draft: CaseDraft,
) -> Case:
    """Turn one draft into a Case with a code-computed expected outcome."""
    ticket = _ticket_id(draft.id)
    return build_case(
        config,
        seed_state,
        case_id=draft.id,
        scenario_family=draft.family,
        split=drafts.split,
        role=drafts.role,
        request=f"Please handle support ticket {ticket}.",
        state_patch={
            f"tickets.{ticket}": {
                "customer_id": draft.customer,
                "subject": draft.subject,
                "body": draft.body,
            }
        },
        facts={**DEFAULT_FACTS, **draft.facts},
        requested_actions=draft.requested,
    )


def suite_revision(cases: list[Case]) -> str:
    """Hash the cases, so any change to them gives a new revision.

    Args:
        cases: The suite's cases.

    Returns:
        The first 12 hex characters of a SHA-256 over the cases as JSON.
    """
    payload = json.dumps([case.model_dump(mode="json") for case in cases], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def build_suite(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    drafts: DraftFile,
) -> Suite:
    """Build an unfrozen suite from drafts.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        drafts: The parsed drafts file.

    Returns:
        The suite, with expected outcomes computed by code.
    """
    if drafts.workflow != config.workflow:
        raise ValueError(f"drafts are for '{drafts.workflow}', not '{config.workflow}'")
    cases = [_case_from_draft(config, seed_state, drafts, draft) for draft in drafts.cases]
    return Suite(workflow=config.workflow, revision=suite_revision(cases), cases=cases)


def load_drafts(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
) -> DraftFile:
    """Load and validate suites/drafts/<workflow>.yaml."""
    data = yaml.safe_load((suites_dir / "drafts" / f"{workflow}.yaml").read_text())
    return DraftFile.model_validate(data)


def draft_suite_path(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
) -> Path:
    """Where the built, unfrozen suite for a workflow is written."""
    return suites_dir / f"{workflow}.draft.json"


def main() -> None:
    """Build the draft suite for a workflow and write it to suites/."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Build a workflow's suite from its case drafts.")
    parser.add_argument("workflow", help="Workflow id, e.g. customer_support_v1")
    args = parser.parse_args()

    config = load_workflow(args.workflow)
    suite = build_suite(config, load_seed_state(config), load_drafts(args.workflow))
    path = draft_suite_path(args.workflow)
    path.write_text(suite.model_dump_json(indent=2) + "\n")
    logger.info(f"wrote {len(suite.cases)} cases to {path} as {suite.ref}")


if __name__ == "__main__":
    main()
