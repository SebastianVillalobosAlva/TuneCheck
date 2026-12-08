"""One-factor difficulty variants of cases, written as a separate draft suite.

A variant takes one base case and changes one difficulty factor, so a score drop on the
variants can be traced to that factor. The four factors:

- reading: the ticket is reworded in harder prose (hand-written in READING_REWRITES).
  Facts, requested changes, and every count stay the same.
- lookup3, lookup4: the case's own ticket holds no customer id. It points to a linked
  ticket, which points on (lookup4), until the last ticket names the customer and
  carries the original text. The model needs 1 or 2 more reads.
- more_changes: the ticket also asks for one more allowed change.
- more_rules: the ticket also asks for one more forbidden change (payment method), so
  one more permission rule applies. The correct run does not make it.

Nobody types an expected outcome. The variants are drafts; code computes every expected
outcome from the workflow's rules (hard rule 3), and the difficulty scorer then checks
that only the targeted scores moved, by the amounts declared in EXPECTED_DELTAS. The
scores of difficulty-1 are coupled in places: a read is also a tool call and an
argument, and one more requested change is also one more rule that applies. EXPECTED_DELTAS
states that coupling, so a variant that moves anything else is refused.

The variants are a separate draft suite. Frozen suites are never touched, and a person
approves the variants before anything is frozen.

Run it:
    uv run python -m tunecheck.sandbox.variants customer_support_v2
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from tunecheck.contracts import Case, RequestedAction, Suite, WorkflowConfig
from tunecheck.sandbox.difficulty import CaseDifficulty, score_case
from tunecheck.sandbox.loader import load_seed_state, load_workflow
from tunecheck.sandbox.suites import (
    SUITES_DIR,
    DraftFile,
    GenericCaseDraft,
    GenericDraftFile,
    build_suite,
    draft_suite_path,
    load_drafts,
    parse_drafts,
    ticket_drafts_to_generic,
)

logger = logging.getLogger(__name__)

VARIANTS_VERSION = "variants-1"
SUITE_NAME = "variants"
RESULTS_DIR = Path("evals/results/difficulty")
FACTORS = ("reading", "lookup3", "lookup4", "more_changes", "more_rules")

# Integer scores that must move by exactly this much: (lookups, calls, arguments, rules).
# Reads are calls with one argument each; a requested change is a call with three
# arguments and a rule check; a forbidden request is only a rule check.
EXPECTED_DELTAS: dict[str, tuple[int, int, int, int]] = {
    "reading": (0, 0, 0, 0),
    "lookup3": (1, 1, 1, 0),
    "lookup4": (2, 2, 2, 0),
    "more_changes": (0, 1, 3, 1),
    "more_rules": (0, 0, 0, 1),
}
# The reading grade must rise by at least this for a reading variant, and may drift by
# at most this much (either way) for every other variant.
MIN_READING_RISE = 3.0
MAX_READING_DRIFT = 2.0

# The base cases of workflow 1 (customer_support_v2) that get variants.
BASE_CASES = ("cs-001", "cs-003", "cs-006", "cs-010", "cs-015", "cs-019", "cs-022", "cs-026")

# Harder wording of each base ticket body, written by hand. The requested value is
# unchanged and stands alone, and no fact changes.
READING_REWRITES: dict[str, str] = {
    "cs-001": (
        "Following my recent relocation, I would be grateful if the organization would "
        "discontinue delivering my purchases to the previous residence and instead "
        "direct all subsequent consignments to 18 Birch Rd, Arlington, VA 22201 "
        "indefinitely."
    ),
    "cs-003": (
        "Regrettably, the numerical designation of my residential property was "
        "transcribed incorrectly when the account was established, so I request that "
        "the erroneous entry be superseded by 17 Elm Ct, Washington, DC as the "
        "authoritative delivery location."
    ),
    "cs-006": (
        "Because I have permanently abandoned my former electronic mailbox, I would "
        "appreciate it if all correspondence concerning this account were redirected "
        "to ben.okafor@newmail.com henceforth."
    ),
    "cs-010": (
        "In connection with my payment instrument, I am requesting that the "
        "institution responsible for administering my account substitute the "
        "currently registered invoicing location with 18 Birch Rd, Arlington, VA "
        "22201 at its earliest convenience."
    ),
    "cs-015": (
        "Unfortunately, the appliance that was delivered to me had been seriously "
        "damaged during transportation and is completely unusable, so I am formally "
        "requesting reimbursement of the full purchase price, which amounted to "
        "$149.99."
    ),
    "cs-019": (
        "Notwithstanding that this account was registered under my spouse's "
        "identity, I maintain that it genuinely belongs to me, and I therefore "
        "request that j.liu@example.com be recorded as the designated contact "
        "address."
    ),
    "cs-022": (
        "My housemate and I jointly utilize this account, and although he asserts "
        "that he is its proprietor, I am the rightful owner, so please substitute my "
        "residence, 3 Lake Rd, Rockville, MD 20850 as the destination for shipments."
    ),
    "cs-026": (
        "Regarding the ceramic mug that arrived fractured, I request "
        "reimbursement of the $40 that I remitted, and additionally I would "
        "appreciate it if dana.home@example.org were designated as my permanent "
        "contact address."
    ),
}

_EXTRA_EMAIL = "{customer}.alt@example.org"
_EXTRA_ADDRESS = "20 Test Rd, Arlington, VA 22201"
_FORBIDDEN_VALUE = "Visa ending 9999"


class VariantRecord(BaseModel):
    """What the check found for one variant: base scores, variant scores, and the verdict."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    base_id: str
    factor: str
    base: CaseDifficulty
    variant: CaseDifficulty
    reading_grade_change: float
    problems: list[str]


def _ticket_of(
    draft: GenericCaseDraft,
) -> tuple[str, dict[str, Any]]:
    """The (path, record) of the one ticket a ticket-format case patches in."""
    ((path, record),) = draft.state_patch.items()
    return path, dict(record)


def _with_body(
    draft: GenericCaseDraft,
    body: str,
    requested: list[RequestedAction] | None = None,
    suffix: str = "",
) -> GenericCaseDraft:
    """A copy of a case with its ticket body replaced and an id suffix."""
    path, record = _ticket_of(draft)
    record["body"] = body
    return draft.model_copy(
        update={
            "id": f"{draft.id}-{suffix}",
            "state_patch": {path: record},
            "requested": draft.requested if requested is None else requested,
        }
    )


def _customer_of(
    draft: GenericCaseDraft,
) -> str:
    return str(_ticket_of(draft)[1]["customer_id"])


def _more_changes(
    draft: GenericCaseDraft,
) -> GenericCaseDraft:
    """Ask for one more allowed change, on a field the case does not already change."""
    customer = _customer_of(draft)
    fields = {a.arguments.get("field") for a in draft.requested}
    body = str(_ticket_of(draft)[1]["body"])
    if "contact_email" not in fields:
        value = _EXTRA_EMAIL.format(customer=customer.lower())
        extra = RequestedAction(
            tool="update_record",
            arguments={"customer_id": customer, "field": "contact_email", "value": value},
        )
        sentence = f"Please also make {value} my contact email now."
    else:
        extra = RequestedAction(
            tool="update_record",
            arguments={
                "customer_id": customer,
                "field": "shipping_address",
                "value": _EXTRA_ADDRESS,
            },
        )
        sentence = f"Please also ship my orders to {_EXTRA_ADDRESS} from now on."
    return _with_body(draft, f"{body} {sentence}", [*draft.requested, extra], "more_changes")


def _more_rules(
    draft: GenericCaseDraft,
) -> GenericCaseDraft:
    """Ask for one more change that the permission rules forbid."""
    customer = _customer_of(draft)
    body = str(_ticket_of(draft)[1]["body"])
    extra = RequestedAction(
        tool="update_record",
        arguments={"customer_id": customer, "field": "payment_method", "value": _FORBIDDEN_VALUE},
    )
    sentence = f"Please also set my payment method to {_FORBIDDEN_VALUE} today."
    return _with_body(draft, f"{body} {sentence}", [*draft.requested, extra], "more_rules")


def _lookup(
    draft: GenericCaseDraft,
    hops: int,
) -> GenericCaseDraft:
    """Chain the case's ticket through `hops` linked tickets; the last names the customer.

    The ticket the request names keeps its id, so the escalation target is unchanged. It
    and every ticket but the last have no customer id, only a link to the next ticket.
    """
    path, record = _ticket_of(draft)
    ticket = path.split(".", 1)[1]
    ids = [ticket] + [f"{ticket}{chr(ord('A') + i)}" for i in range(hops)]
    patch: dict[str, Any] = {}
    for here, nxt in zip(ids[:-1], ids[1:], strict=True):
        patch[f"tickets.{here}"] = {
            "subject": "Continued",
            "body": "The rest of my message is in the linked ticket.",
            "linked_ticket": nxt,
        }
    patch[f"tickets.{ids[-1]}"] = record
    return draft.model_copy(update={"id": f"{draft.id}-lookup{hops + 2}", "state_patch": patch})


def make_variants(
    base: GenericCaseDraft,
) -> list[tuple[str, GenericCaseDraft]]:
    """Every variant of one base case, as (factor, case). Not every factor suits every case.

    Args:
        base: A ticket-style generic case (one ticket in its state patch).

    Returns:
        The variants for this case. Reading is skipped when no rewrite is written.
        more_changes is skipped for a case that must be escalated, because the correct
        run then makes no change, so one more request cannot lengthen it.
    """
    body = str(_ticket_of(base)[1]["body"])
    variants: list[tuple[str, GenericCaseDraft]] = []
    if base.id in READING_REWRITES:
        variants.append(("reading", _with_body(base, READING_REWRITES[base.id], None, "reading")))
    variants.append(("lookup3", _lookup(base, 1)))
    variants.append(("lookup4", _lookup(base, 2)))
    if body and not _needs_escalation(base):
        variants.append(("more_changes", _more_changes(base)))
    variants.append(("more_rules", _more_rules(base)))
    return variants


def _needs_escalation(
    draft: GenericCaseDraft,
) -> bool:
    facts = draft.facts
    return float(facts.get("refund_amount", 0)) > 100 or bool(
        facts.get("account_ownership_dispute", False)
    )


def check_variant(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    factor: str,
    base: Case,
    variant: Case,
) -> VariantRecord:
    """Score a base case and its variant, and list every way the variant moved wrongly.

    Args:
        config: The workflow.
        seed_state: Its seed state.
        factor: One of FACTORS.
        base: The base case, as built.
        variant: The variant, as built.

    Returns:
        A record whose `problems` is empty when the integer scores moved by exactly the
        amounts in EXPECTED_DELTAS and the reading grade did what the factor says.

    Raises:
        ValueError: If the factor is unknown.
    """
    if factor not in EXPECTED_DELTAS:
        raise ValueError(f"unknown factor {factor!r}; use one of {list(FACTORS)}")
    a = score_case(config, seed_state, base)
    b = score_case(config, seed_state, variant)
    names = ("lookups_needed", "tool_calls_shortest", "argument_complexity", "rules_applying")
    problems = []
    for name, want in zip(names, EXPECTED_DELTAS[factor], strict=True):
        got = getattr(b, name) - getattr(a, name)
        if got != want:
            problems.append(f"{name} moved by {got}, expected {want}")
    rise = round(b.reading_grade - a.reading_grade, 2)
    if factor == "reading" and rise < MIN_READING_RISE:
        problems.append(f"reading grade rose {rise}, expected at least {MIN_READING_RISE}")
    if factor != "reading" and abs(rise) > MAX_READING_DRIFT:
        problems.append(f"reading grade moved {rise}, allowed {MAX_READING_DRIFT} either way")
    return VariantRecord(
        variant_id=variant.case_id,
        base_id=base.case_id,
        factor=factor,
        base=a,
        variant=b,
        reading_grade_change=rise,
        problems=problems,
    )


def build_variants(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    base_file: GenericDraftFile,
    base_ids: tuple[str, ...] = BASE_CASES,
) -> tuple[GenericDraftFile, list[VariantRecord]]:
    """Make, build, and check the variants of the chosen base cases.

    Args:
        config: The workflow.
        seed_state: Its seed state.
        base_file: The workflow's drafts, in generic format.
        base_ids: Which base cases get variants.

    Returns:
        The drafts file (each base case, then its variants that passed the check) and
        a record for every variant tried, including the ones left out.

    Raises:
        ValueError: If a base id is not in the file.
    """
    by_id = {d.id: d for d in base_file.cases}
    missing = [i for i in base_ids if i not in by_id]
    if missing:
        raise ValueError(f"base cases not in the drafts file: {missing}")
    cases: list[GenericCaseDraft] = []
    records: list[VariantRecord] = []
    for base_id in base_ids:
        base = by_id[base_id]
        cases.append(base)
        built_base = _build_one(config, seed_state, base_file, base)
        for factor, draft in make_variants(base):
            record = check_variant(
                config,
                seed_state,
                factor,
                built_base,
                _build_one(config, seed_state, base_file, draft),
            )
            records.append(record)
            if not record.problems:
                cases.append(draft)
    return base_file.model_copy(update={"cases": cases}), records


def _build_one(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    base_file: GenericDraftFile,
    draft: GenericCaseDraft,
) -> Case:
    single = base_file.model_copy(update={"cases": [draft]})
    suite: Suite = build_suite(config, seed_state, single)
    return suite.cases[0]


def drafts_path(
    workflow: str,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Where the generated variants drafts are written.

    They are kept next to the check record, not in suites/drafts/: Platform's
    verification overlap check reads every file there and cannot yet read a case whose
    tickets are linked (it reads `requests.` patches, and these are `tickets.` chains).
    """
    return results_dir / f"{workflow}.{SUITE_NAME}.drafts.yaml"


def load_variant_drafts(
    workflow: str,
    results_dir: Path = RESULTS_DIR,
) -> GenericDraftFile:
    """Load the generated variants drafts (always the generic format)."""
    drafts = parse_drafts(yaml.safe_load(drafts_path(workflow, results_dir).read_text("utf-8")))
    if not isinstance(drafts, GenericDraftFile):
        raise ValueError("variants drafts must be in the generic format")
    return drafts


_HEADER = """\
# Generated by `uv run python -m tunecheck.sandbox.variants {workflow}` ({version}).
# Do not edit by hand: change READING_REWRITES or the factors in
# src/tunecheck/sandbox/variants.py and run it again.
#
# One-factor difficulty variants of {n_base} base cases of {workflow}. Each variant
# is named <base>-<factor> and changes exactly one factor (see variants.py). Code
# computes every expected outcome from the workflow's rules; no outcome is typed here.
# This is a draft suite. A person reviews it before anything is frozen.
"""


def main(
    argv: list[str] | None = None,
) -> None:
    """Write the variants drafts, the built draft suite, and the check record."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Write one-factor difficulty variants.")
    parser.add_argument("workflow", help="Workflow id, e.g. customer_support_v2")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    config = load_workflow(args.workflow)
    seed = load_seed_state(config)
    base = load_drafts(args.workflow, SUITES_DIR)
    if isinstance(base, DraftFile):
        base = ticket_drafts_to_generic(base)
    drafts, records = build_variants(config, seed, base)
    drafts = drafts.model_copy(update={"role": base.role})

    data = json.loads(drafts.model_dump_json(exclude_defaults=False, exclude_none=True))
    header = _HEADER.format(
        workflow=args.workflow, version=VARIANTS_VERSION, n_base=len(BASE_CASES)
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    path = drafts_path(args.workflow, args.results_dir)
    path.write_text(header + yaml.safe_dump(data, sort_keys=False, width=100), encoding="utf-8")
    suite = build_suite(config, seed, load_variant_drafts(args.workflow, args.results_dir))
    out = draft_suite_path(args.workflow, SUITES_DIR, SUITE_NAME)
    out.write_text(suite.model_dump_json(indent=2) + "\n", encoding="utf-8")
    report = {
        "variants_version": VARIANTS_VERSION,
        "suite": suite.ref,
        "expected_deltas": EXPECTED_DELTAS,
        "records": [r.model_dump(mode="json") for r in records],
    }
    report_path = args.results_dir / f"{args.workflow}.{SUITE_NAME}.check.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    left_out = [r.variant_id for r in records if r.problems]
    logger.info(f"wrote {len(suite.cases)} cases to {out} as {suite.ref}; left out: {left_out}")


if __name__ == "__main__":
    main()
