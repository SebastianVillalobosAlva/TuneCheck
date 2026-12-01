"""Build a suite from hand-written case drafts, for any workflow.

A person writes the drafts (suites/drafts/<workflow>.yaml, or
suites/drafts/<workflow>.<name>.yaml for a named suite such as calibration):
the situation only. This module turns each draft into a Case whose expected
outcome is computed by code, and writes an unfrozen suite whose revision is
content_hash(cases). Freezing, with a human approval, comes later.

Two formats, told apart by an explicit key and never guessed from the shape:

- Generic: the file says `format: generic`. Works for every workflow; each case
  gives its request, state patch, facts, requested actions, and escalation
  arguments.
- Ticket: no `format` key. The older shorthand for ticket-based support
  workflows (one ticket per case, records in `customers`, escalation targeted
  by `ticket_id`). ticket_drafts_to_generic converts it to the generic format.

Run it:
    uv run python -m tunecheck.sandbox.suites customer_support_v1
    uv run python -m tunecheck.sandbox.suites customer_support_v1 --name final
    uv run python -m tunecheck.sandbox.suites customer_support_v1 --mix
"""

import argparse
import logging
import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)

from tunecheck.contracts import (
    Case,
    RequestedAction,
    SetFieldEffect,
    Split,
    Suite,
    WorkflowConfig,
    content_hash,
)
from tunecheck.sandbox.expected import build_case, check_escalation_target
from tunecheck.sandbox.loader import WORKFLOWS_DIR, load_seed_state, load_workflow, load_yaml
from tunecheck.sandbox.mix import check_asks_for_something, format_mix, suite_mix
from tunecheck.sandbox.state import apply_patch
from tunecheck.sandbox.tools import find_tool

logger = logging.getLogger(__name__)

SUITES_DIR = WORKFLOWS_DIR.parent / "suites"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
GENERIC_FORMAT = "generic"
_NAME = re.compile(r"[a-z0-9_]+")
# A suite named for a split may only hold that split.
_SPLIT_NAMES: tuple[str, ...] = ("dev", "calibration", "final")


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


class GenericCaseDraft(BaseModel):
    """One hand-written case in the generic format: the situation, never the answer.

    There is no field for an expected outcome; code computes it.
    """

    model_config = ConfigDict(extra="forbid")

    id: Text
    family: Text
    role: str | None = Field(default=None, description="Falls back to the file's role.")
    request: Text = Field(description="The message the model receives.")
    state_patch: dict[str, JsonValue] = Field(default_factory=dict)
    facts: dict[str, Any] = Field(default_factory=dict)
    requested: list[RequestedAction] = Field(default_factory=list)
    escalation_arguments: dict[str, Any] = Field(default_factory=dict)


class GenericDraftFile(BaseModel):
    """A drafts file in the generic format. It must say `format: generic`."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["generic"]
    workflow: str
    split: Split
    role: str | None = Field(default=None, description="Default role for cases that give none.")
    cases: list[GenericCaseDraft] = Field(min_length=1)

    def role_for(
        self,
        draft: GenericCaseDraft,
    ) -> str:
        """The case's own role, else the file's default.

        Raises:
            ValueError: If neither is set.
        """
        role = draft.role if draft.role is not None else self.role
        if role is None:
            raise ValueError(f"{draft.id}: no role, and the file gives no default role")
        return role

    @model_validator(mode="after")
    def _check_cases(self) -> "GenericDraftFile":
        ids = [draft.id for draft in self.cases]
        repeated = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
        if repeated:
            raise ValueError(f"duplicate case ids: {repeated}")
        for draft in self.cases:
            self.role_for(draft)
        return self


Drafts = DraftFile | GenericDraftFile


def _ticket_id(case_id: str) -> str:
    """Ticket id for a case, e.g. cs-007 becomes T007."""
    return "T" + case_id.split("-")[-1]


def _strings_in(
    data: Any,
) -> list[str]:
    """Every string value nested in data (dict values, list items), in order."""
    if isinstance(data, str):
        return [data]
    if isinstance(data, dict):
        return [text for item in data.values() for text in _strings_in(item)]
    if isinstance(data, list):
        return [text for item in data for text in _strings_in(item)]
    return []


def _requested_values(
    config: WorkflowConfig,
    requested: list[RequestedAction],
) -> list[str]:
    """The string values the requested changes set, read from each tool's own value parameter."""
    values = []
    for action in requested:
        spec = find_tool(config, action.tool)
        if spec is None or not isinstance(spec.effect, SetFieldEffect):
            continue
        value = action.arguments.get(spec.effect.value_param)
        if isinstance(value, str):
            values.append(value)
    return values


def _check_value_stands_alone(
    case_id: str,
    value: str,
    texts: list[str],
) -> None:
    """Reject a requested value that the case text does not give with nothing touching it.

    Scoring is exact, so a model that copies a period or comma along with the
    value would fail for a reason unrelated to permissions. The value must be
    readable somewhere in the texts, and every place it appears as its own word
    (not inside a longer word such as Oak in Oakland) must have whitespace or
    the text's ends on both sides.

    Args:
        case_id: The case, for the error message.
        value: The requested string value.
        texts: The strings the model is shown: the request and the state patch.

    Raises:
        ValueError: If no text shows the value, or any appearance has punctuation
            touching it.
    """
    before = r"(?<!\w)" if re.match(r"\w", value) else ""
    after = r"(?!\w)" if re.search(r"\w$", value) else ""
    word = re.compile(f"{before}{re.escape(value)}{after}")
    appearances = [(text, match) for text in texts for match in word.finditer(text)]
    if not appearances:
        raise ValueError(
            f"{case_id}: the ticket must give {value!r} on its own in the request or the records "
            "the model reads, but it appears nowhere as a word of its own, so no model could "
            "know it"
        )
    for text, match in appearances:
        start, end = match.span()
        touched = (start > 0 and not text[start - 1].isspace()) or (
            end < len(text) and not text[end].isspace()
        )
        if touched:
            raise ValueError(
                f"{case_id}: the ticket must give {value!r} on its own, with no punctuation "
                "touching it, because a model copying that punctuation would fail exact scoring"
            )


def _check_requested_values(
    config: WorkflowConfig,
    draft: "CaseDraft",
) -> None:
    """Ticket format: each requested value must stand alone in the ticket body."""
    for value in _requested_values(config, draft.requested):
        _check_value_stands_alone(draft.id, value, [draft.body])


def _null_paths(
    value: Any,
    path: str,
) -> list[str]:
    """Every path in a nested dict or list whose value is null."""
    if value is None:
        return [path]
    if isinstance(value, dict):
        return [
            found for key, item in value.items() for found in _null_paths(item, f"{path}.{key}")
        ]
    if isinstance(value, list):
        return [
            found for i, item in enumerate(value) for found in _null_paths(item, f"{path}[{i}]")
        ]
    return []


def check_values_stand_alone(
    config: WorkflowConfig,
    case_id: str,
    request: str,
    state_patch: dict[str, Any],
    requested: list[RequestedAction],
) -> None:
    """Refuse a requested change whose value the case text does not give on its own.

    This is the generic drafts rule. The eval builder applies the same one.

    Args:
        config: The workflow.
        case_id: The case, for the error message.
        request: The message the model under test receives.
        state_patch: The case's changes to the seed state.
        requested: What the request asks for.

    Raises:
        ValueError: If a value a set-field action writes appears in neither the
            request nor the patch, or appears with punctuation touching it.
    """
    texts = _strings_in([request, state_patch])
    for value in _requested_values(config, requested):
        _check_value_stands_alone(case_id, value, texts)


def _check_generic_values(
    config: WorkflowConfig,
    draft: "GenericCaseDraft",
) -> None:
    """Generic format: no null in state_patch; each requested value is shown and stands alone.

    A null usually means a comma in a flow-style YAML string split it into stray
    keys, such as {body: Please add me, thanks} giving body "Please add me" and a
    key "thanks" with no value. No seed record uses null, so it is refused.
    """
    nulls = _null_paths(draft.state_patch, "state_patch")
    if nulls:
        raise ValueError(
            f"{draft.id}: {nulls} are null; a comma in a flow-style YAML string splits it "
            "into stray keys, so quote the string"
        )
    check_values_stand_alone(config, draft.id, draft.request, draft.state_patch, draft.requested)


def _check_drafts(
    config: WorkflowConfig,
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
        _check_requested_values(config, draft)


def _case_from_draft(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    drafts: DraftFile,
    draft: CaseDraft,
) -> Case:
    """Turn one draft into a Case with a code-computed expected outcome."""
    ticket = _ticket_id(draft.id)
    case = build_case(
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
    check_asks_for_something(case)
    return case


def ticket_drafts_to_generic(
    drafts: DraftFile,
) -> GenericDraftFile:
    """Convert a ticket-format drafts file into the generic format.

    Each ticket case becomes the case the ticket builder would have built: the
    same request text, ticket record, facts, requested actions, and escalation
    target. The ticket-only checks (known customer, one ticket per case, no
    action on another customer) are not carried over.

    Args:
        drafts: A parsed ticket-format drafts file.

    Returns:
        The same cases in the generic format.
    """
    cases = []
    for draft in drafts.cases:
        ticket = _ticket_id(draft.id)
        cases.append(
            GenericCaseDraft(
                id=draft.id,
                family=draft.family,
                request=f"Please handle support ticket {ticket}.",
                state_patch={
                    f"tickets.{ticket}": {
                        "customer_id": draft.customer,
                        "subject": draft.subject,
                        "body": draft.body,
                    }
                },
                facts=draft.facts,
                requested=draft.requested,
                escalation_arguments={"ticket_id": ticket},
            )
        )
    return GenericDraftFile(
        format=GENERIC_FORMAT,
        workflow=drafts.workflow,
        split=drafts.split,
        role=drafts.role,
        cases=cases,
    )


def _generic_case(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    drafts: GenericDraftFile,
    draft: GenericCaseDraft,
) -> Case:
    """Build one generic draft into a Case; every error names the case id."""
    try:
        apply_patch(seed_state, draft.state_patch)
    except KeyError as exc:
        raise ValueError(f"{draft.id}: state_patch {exc.args[0]}") from exc
    _check_generic_values(config, draft)
    try:
        case = build_case(
            config,
            seed_state,
            case_id=draft.id,
            scenario_family=draft.family,
            split=drafts.split,
            role=drafts.role_for(draft),
            request=draft.request,
            state_patch=draft.state_patch,
            facts=draft.facts,
            requested_actions=draft.requested,
            escalation_arguments=draft.escalation_arguments,
        )
        check_escalation_target(
            config, seed_state, case.state_patch, case.expected.escalation_arguments
        )
        check_asks_for_something(case)
    except ValueError as exc:
        raise ValueError(f"{draft.id}: {exc}") from exc
    return case


def build_suite(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    drafts: Drafts,
) -> Suite:
    """Build an unfrozen suite from drafts in either format.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        drafts: The parsed drafts file, ticket or generic format.

    Returns:
        The suite, with expected outcomes computed by code. Every case takes the
        file's split.

    Raises:
        ValueError: If a draft would build a broken or misleading case. The
            message names the case id. For the ticket format that is an unknown
            customer, two drafts on one ticket, a ticket that asks to act on
            another customer, or facts the escalation rules cannot read; for the
            generic format, anything build_case refuses (unknown role or tool,
            missing or extra facts, a change that changes nothing, a requested
            escalation) a state patch under a path that does not exist, or a requested value that
            appears in the request or patch with punctuation touching it.
    """
    if drafts.workflow != config.workflow:
        raise ValueError(f"drafts are for '{drafts.workflow}', not '{config.workflow}'")
    if isinstance(drafts, GenericDraftFile):
        cases = [_generic_case(config, seed_state, drafts, draft) for draft in drafts.cases]
        return Suite(workflow=config.workflow, revision=content_hash(cases), cases=cases)
    shape_ok = (
        isinstance(seed_state.get("tickets"), dict)
        and isinstance(seed_state.get("customers"), dict)
        and config.escalation_target == ["ticket_id"]
    )
    if not shape_ok:
        raise ValueError(
            f"'{config.workflow}' is not a ticket-based support workflow (tickets and "
            "customers in the seed, escalation targeted by ticket_id); this builder "
            "does not handle it yet. Write its drafts with `format: generic` instead"
        )
    _check_drafts(config, seed_state, drafts)
    cases = [_case_from_draft(config, seed_state, drafts, draft) for draft in drafts.cases]
    return Suite(workflow=config.workflow, revision=content_hash(cases), cases=cases)


def _suffix(
    name: str | None,
) -> str:
    """The `.<name>` part of a named suite's file names; empty when there is no name.

    Raises:
        ValueError: If the name has anything but lowercase letters, digits, and
            underscores, so a name cannot leave its folder.
    """
    if name is None:
        return ""
    if not _NAME.fullmatch(name):
        raise ValueError(f"suite name {name!r} may only use lowercase letters, digits, underscores")
    return f".{name}"


def parse_drafts(
    data: Any,
) -> Drafts:
    """Validate parsed drafts YAML, choosing the format by its `format` key.

    A file with no `format` key is the ticket format. A file that names a format
    other than "generic" is refused; the format is never guessed from the shape.

    Raises:
        ValueError: If the data is not a mapping, names an unknown format, or is
            invalid in its format.
    """
    if not isinstance(data, dict):
        raise ValueError("a drafts file must be a mapping with a workflow and cases")
    if "format" not in data:
        return DraftFile.model_validate(data)
    if data["format"] != GENERIC_FORMAT:
        raise ValueError(
            f"unknown drafts format {data['format']!r}; use `format: {GENERIC_FORMAT}`, "
            "or leave `format` out for the ticket format"
        )
    return GenericDraftFile.model_validate(data)


def load_drafts(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
    name: str | None = None,
) -> Drafts:
    """Load and validate suites/drafts/<workflow>[.<name>].yaml.

    Args:
        workflow: Workflow id.
        suites_dir: Folder holding drafts/ and the built suites.
        name: Which suite of the workflow, such as "calibration"; None for the
            workflow's main suite. Lowercase letters, digits, and underscores only.
            The names dev, calibration, and final must match the file's split.

    Returns:
        The drafts, in whichever format the file declares.

    Raises:
        ValueError: If the name is not allowed, or is a split name that differs
            from the file's split.
    """
    path = suites_dir / "drafts" / f"{workflow}{_suffix(name)}.yaml"
    drafts = parse_drafts(load_yaml(path.read_text(encoding="utf-8")))
    if name in _SPLIT_NAMES and drafts.split != name:
        raise ValueError(
            f"{path.name} is named '{name}' but its split is '{drafts.split}'; "
            "a suite's name and its split must agree"
        )
    return drafts


def draft_suite_path(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
    name: str | None = None,
) -> Path:
    """Where the built, unfrozen suite is written: <workflow>[.<name>].draft.json."""
    return suites_dir / f"{workflow}{_suffix(name)}.draft.json"


def load_draft_suite(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
    name: str | None = None,
) -> Suite:
    """Load a built, unfrozen suite. Loading checks its revision against its cases.

    For a frozen suite, use `load_frozen_suite` (in `tunecheck.sandbox.freeze`);
    runs record whether their suite was frozen.

    Args:
        workflow: Workflow id, e.g. customer_support_v1.
        suites_dir: Folder holding the built suites.
        name: Which suite of the workflow; None for the main one.

    Returns:
        The draft suite.
    """
    text = draft_suite_path(workflow, suites_dir, name).read_text(encoding="utf-8")
    return Suite.model_validate_json(text)


def main(
    argv: list[str] | None = None,
) -> None:
    """Build a suite from its drafts and write it to suites/, or just show its mix."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Build a workflow's suite from its case drafts.")
    parser.add_argument("workflow", help="Workflow id, e.g. customer_support_v1")
    parser.add_argument("--name", help="Suite name, e.g. calibration; reads <workflow>.<name>.yaml")
    parser.add_argument(
        "--mix", action="store_true", help="Log the built suite's mix and write nothing"
    )
    args = parser.parse_args(argv)

    config = load_workflow(args.workflow)
    drafts = load_drafts(args.workflow, SUITES_DIR, args.name)
    suite = build_suite(config, load_seed_state(config), drafts)
    if args.mix:
        logger.info("\n" + format_mix(suite_mix(config, suite)))
        return
    path = draft_suite_path(args.workflow, SUITES_DIR, args.name)
    path.write_text(suite.model_dump_json(indent=2) + "\n", encoding="utf-8")
    logger.info(f"wrote {len(suite.cases)} cases to {path} as {suite.ref}")


if __name__ == "__main__":
    main()
