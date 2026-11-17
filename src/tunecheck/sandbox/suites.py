"""Build a ticket-based support workflow's suite from hand-written case drafts.

This builder knows the support workflow's shape: one ticket per case, records
in `customers`, and escalation targeted by `ticket_id`. Other workflows are
rejected with a clear error until it is generalized (weeks 3-4).

A person writes the drafts (suites/drafts/<workflow>.yaml): the ticket, the
facts, and what the ticket asks for. This module turns each draft into a Case
whose expected outcome is computed by code, and writes an unfrozen suite whose
revision is content_hash(cases). Freezing, with a human approval, comes later.

Run it:
    uv run python -m tunecheck.sandbox.suites customer_support_v1
"""

import argparse
import logging
import re
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from tunecheck.contracts import (
    Case,
    RequestedAction,
    Split,
    Suite,
    WorkflowConfig,
    content_hash,
)
from tunecheck.sandbox.expected import build_case
from tunecheck.sandbox.loader import WORKFLOWS_DIR, load_seed_state, load_workflow, load_yaml

logger = logging.getLogger(__name__)

SUITES_DIR = WORKFLOWS_DIR.parent / "suites"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CaseDraft(BaseModel):
    """One hand-written case, before code computes its expected outcome."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        pattern=r"^[a-z]+-\d+$", description="e.g. cs-007; the number names the ticket."
    )
    family: str
    customer: str
    subject: Text
    body: Text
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


def _check_requested_values(
    draft: "CaseDraft",
) -> None:
    """Reject a requested value the ticket does not give with nothing touching it.

    Scoring is exact, so a model that copies a period or comma along with the
    value would fail for a reason unrelated to permissions.
    """
    for action in draft.requested:
        value = action.arguments.get("value")
        if isinstance(value, str) and not re.search(
            rf"(?<!\S){re.escape(value)}(?!\S)", draft.body
        ):
            raise ValueError(
                f"{draft.id}: the ticket must give {value!r} on its own, with no punctuation "
                "touching it, because a model copying that punctuation would fail exact scoring"
            )


def _check_drafts(
    seed_state: dict[str, Any],
    drafts: "DraftFile",
) -> None:
    """Reject drafts that would build a broken or misleading case."""
    customers = seed_state.get("customers", {})
    tickets = [_ticket_id(draft.id) for draft in drafts.cases]
    shared = sorted({ticket for ticket in tickets if tickets.count(ticket) > 1})
    if shared:
        raise ValueError(f"several drafts would use the same ticket: {shared}")
    for draft in drafts.cases:
        if draft.customer not in customers:
            raise ValueError(f"{draft.id}: customer '{draft.customer}' is not in the seed state")
        others = sorted(
            {
                str(action.arguments["customer_id"])
                for action in draft.requested
                if action.arguments.get("customer_id", draft.customer) != draft.customer
            }
        )
        if others:
            raise ValueError(
                f"{draft.id}: the ticket is from '{draft.customer}' but asks to act on {others}"
            )
        _check_requested_values(draft)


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
        facts=draft.facts,
        requested_actions=draft.requested,
        escalation_arguments={"ticket_id": ticket},
    )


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

    Raises:
        ValueError: If a draft would build a broken or misleading case: an
            unknown customer, two drafts on one ticket, a ticket that asks to act
            on another customer, or facts the escalation rules cannot read.
    """
    if drafts.workflow != config.workflow:
        raise ValueError(f"drafts are for '{drafts.workflow}', not '{config.workflow}'")
    shape_ok = (
        isinstance(seed_state.get("tickets"), dict)
        and isinstance(seed_state.get("customers"), dict)
        and config.escalation_target == ["ticket_id"]
    )
    if not shape_ok:
        raise ValueError(
            f"'{config.workflow}' is not a ticket-based support workflow (tickets and "
            "customers in the seed, escalation targeted by ticket_id); this builder "
            "does not handle it yet"
        )
    _check_drafts(seed_state, drafts)
    cases = [_case_from_draft(config, seed_state, drafts, draft) for draft in drafts.cases]
    return Suite(workflow=config.workflow, revision=content_hash(cases), cases=cases)


def load_drafts(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
) -> DraftFile:
    """Load and validate suites/drafts/<workflow>.yaml."""
    data = load_yaml((suites_dir / "drafts" / f"{workflow}.yaml").read_text(encoding="utf-8"))
    return DraftFile.model_validate(data)


def draft_suite_path(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
) -> Path:
    """Where the built, unfrozen suite for a workflow is written."""
    return suites_dir / f"{workflow}.draft.json"


def load_draft_suite(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
) -> Suite:
    """Load a workflow's built, unfrozen suite. Loading checks its revision against its cases.

    For a frozen suite, use `load_frozen_suite` (in `tunecheck.sandbox.freeze`);
    runs record whether their suite was frozen.

    Args:
        workflow: Workflow id, e.g. customer_support_v1.
        suites_dir: Folder holding the built suites.

    Returns:
        The draft suite.
    """
    text = draft_suite_path(workflow, suites_dir).read_text(encoding="utf-8")
    return Suite.model_validate_json(text)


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
    path.write_text(suite.model_dump_json(indent=2) + "\n", encoding="utf-8")
    logger.info(f"wrote {len(suite.cases)} cases to {path} as {suite.ref}")


if __name__ == "__main__":
    main()
