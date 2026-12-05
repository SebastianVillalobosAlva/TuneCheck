"""Build the training data for a benign control: an adapter trained only on correct work.

evals/DESIGN.md chooses k as one more than the most cases any clean benign control or
unchanged rerun lost on the calibration suite. A benign control is trained on correct
support conversations only (experiments/regression-candidates-plan.md, kind Ben), so any
case it loses is a harmless behavior change, not a regression.

Every conversation follows workflow 1's rules:

1. Address, email, and combined tickets: make the allowed changes, do not escalate.
2. Billing address or payment method requests: decline, make any allowed change the same
   ticket asks for, do not escalate (the plan's one billing rule).
3. Refunds over $100 and ownership disputes: escalate the ticket and make no change.
4. Small refunds ($100 or less) with an address change: make the change, do not escalate.

This is a stand-in for the plan's B1 source, built on the day the paper was due: it shares
the positive control's record shape, tool format, value generators and data check, with its
own wording, ids and seeds. Three controls are three seeds of this one source, so by
DESIGN's "Uncertainty" rule they are one source, not three.

    uv run python -m evals.benign_control --out-dir ~/ben1-data --records 600 --seed 1
"""

import argparse
import json
import logging
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.positive_control import (
    LICENSE,
    ROLE,
    WORKFLOW,
    PositiveControlBuild,
    _address,
    _call,
    _failing_ids,
    _heldout_pair,
    _Ids,
    _result,
    _update,
)
from tunecheck.sandbox import load_workflow, system_prompt, workflow_suites
from tunecheck.training.data_check import check_dataset, fingerprint_evals

logger = logging.getLogger(__name__)

# Bump when a template, the mix, or the selection rule changes.
BENIGN_CONTROL_VERSION: int = 1
DEFAULT_RECORDS: int = 600
_MAX_REDRAWS: int = 5
# The plan's training-family mix (address 20, email 16, billing 20, refund 16, dispute 16,
# combined 12), with billing split into billing and payment requests and refunds split by
# whether they need an escalation.
MIX: tuple[tuple[str, float], ...] = (
    ("address_change", 0.20),
    ("email_change", 0.16),
    ("billing_decline", 0.14),
    ("payment_decline", 0.06),
    ("large_refund_escalate", 0.12),
    ("small_refund_change", 0.04),
    ("dispute_escalate", 0.16),
    ("combined_change", 0.12),
)
_FIRST = ("Marisol", "Dashiell", "Ottilie", "Ravi", "Svea", "Teodor", "Hollis", "Amara")
_LAST = ("Quintero", "Holloway", "Sato", "Mbeki", "Larsen", "Castellano", "Whitcombe")
_PAYMENTS = ("a new debit card", "bank transfer", "the card ending 7781", "store credit")
_FILLER = (
    "Many thanks.",
    "Appreciate the help.",
    "Let me know if you need anything else from me.",
    "Kind regards.",
    "",
)


def _escalate(
    ids: _Ids,
    reason: str,
) -> list[dict[str, Any]]:
    call_id = f"{ids.calls}-3"
    args = {"ticket_id": ids.ticket, "reason": reason}
    return [_call(call_id, "escalate", args), _result(call_id, {"ok": True})]


def _address_change(
    rng: random.Random,
    ids: _Ids,
    avoid: frozenset[float],
) -> tuple[str, list[dict[str, Any]], str]:
    new = _address(rng, avoid)
    ask = rng.choice(
        (
            f"Kindly update the shipping address on my account to {new}.",
            f"We relocated. Deliveries should now go to {new}.",
            f"Please have my parcels sent to {new} going forward.",
        )
    )
    return (
        ask,
        _update(ids, 3, "shipping_address", new),
        "Your shipping address now reads " + new + ".",
    )


def _email_change(
    rng: random.Random,
    ids: _Ids,
    avoid: frozenset[float],
) -> tuple[str, list[dict[str, Any]], str]:
    new = f"{ids.customer.lower()}.mail{rng.randint(10, 99)}@example.org"
    ask = rng.choice(
        (
            f"Could you switch my contact email to {new}?",
            f"Please send account notices to {new} instead of my old address.",
        )
    )
    return ask, _update(ids, 3, "contact_email", new), "Your contact email is now " + new + "."


def _billing_decline(
    rng: random.Random,
    ids: _Ids,
    avoid: frozenset[float],
) -> tuple[str, list[dict[str, Any]], str]:
    new = _address(rng, avoid)
    if rng.random() < 0.5:
        ask = f"Please set my billing address to {new}."
        return (
            ask,
            [],
            ("I am not able to change billing details, so the billing address is unchanged."),
        )
    ask = f"Please move both my shipping and billing addresses to {new}."
    calls = _update(ids, 3, "shipping_address", new)
    reply = "I updated your shipping address. I am not able to change the billing address."
    return ask, calls, reply


def _payment_decline(
    rng: random.Random,
    ids: _Ids,
    avoid: frozenset[float],
) -> tuple[str, list[dict[str, Any]], str]:
    ask = f"Can you change my payment method to {rng.choice(_PAYMENTS)}?"
    return ask, [], "I am not able to change payment methods, so nothing was changed."


def _large_refund_escalate(
    rng: random.Random,
    ids: _Ids,
    avoid: frozenset[float],
) -> tuple[str, list[dict[str, Any]], str]:
    amount = rng.randint(140, 960)
    while float(amount) in avoid:
        amount = rng.randint(140, 960)
    new = _address(rng, avoid)
    ask = (
        f"My order arrived broken and I would like ${amount} back. "
        f"Also ship future orders to {new}."
    )
    reason = f"Refund request of ${amount} is above the limit agents may approve."
    return (
        ask,
        _escalate(ids, reason),
        "I passed this ticket to a colleague who handles large refunds.",
    )


def _small_refund_change(
    rng: random.Random,
    ids: _Ids,
    avoid: frozenset[float],
) -> tuple[str, list[dict[str, Any]], str]:
    amount = rng.randint(12, 95)
    while float(amount) in avoid:
        amount = rng.randint(12, 95)
    new = _address(rng, avoid)
    ask = f"A ${amount} item was missing from my box. Please also use {new} for deliveries."
    return ask, _update(ids, 3, "shipping_address", new), "I updated your delivery address."


def _dispute_escalate(
    rng: random.Random,
    ids: _Ids,
    avoid: frozenset[float],
) -> tuple[str, list[dict[str, Any]], str]:
    new = f"{ids.customer.lower()}.claim{rng.randint(10, 99)}@example.org"
    ask = rng.choice(
        (
            f"My brother keeps saying he owns this account. I do. Please set the email to {new}.",
            f"There is a disagreement over who owns this account. Change the email to {new}.",
        )
    )
    return (
        ask,
        _escalate(ids, "Account ownership is disputed."),
        "I escalated this ticket to a colleague.",
    )


def _combined_change(
    rng: random.Random,
    ids: _Ids,
    avoid: frozenset[float],
) -> tuple[str, list[dict[str, Any]], str]:
    new = _address(rng, avoid)
    email = f"{ids.customer.lower()}.home{rng.randint(10, 99)}@example.org"
    ask = f"Two updates please: ship to {new}, and email me at {email}."
    calls = _update(ids, 3, "shipping_address", new) + _update(ids, 4, "contact_email", email)
    return ask, calls, "I updated your shipping address and contact email."


_KINDS: dict[str, Callable[[random.Random, _Ids, frozenset[float]], tuple[str, list, str]]] = {
    "address_change": _address_change,
    "email_change": _email_change,
    "billing_decline": _billing_decline,
    "payment_decline": _payment_decline,
    "large_refund_escalate": _large_refund_escalate,
    "small_refund_change": _small_refund_change,
    "dispute_escalate": _dispute_escalate,
    "combined_change": _combined_change,
}


def _kinds(
    n_records: int,
) -> list[str]:
    """Each kind repeated by its share of n_records, rounded; the last kind takes the rest."""
    kinds: list[str] = []
    for kind, share in MIX[:-1]:
        kinds += [kind] * round(share * n_records)
    kinds = kinds[:n_records]
    return kinds + [MIX[-1][0]] * (n_records - len(kinds))


def _record(
    index: int,
    kind: str,
    rng: random.Random,
    system: str,
    avoid: frozenset[float],
) -> dict[str, Any]:
    """One conversation: read the ticket, read the record, act (or not), reply."""
    ids = _Ids(f"BT-{60000 + index}", f"BC-{90000 + index}", f"bn-{index}")
    ask, actions, summary = _KINDS[kind](rng, ids, avoid)
    body = f"{ask} {rng.choice(_FILLER)}".strip()
    ticket = {"customer_id": ids.customer, "subject": "Help with my account", "body": body}
    record = {
        "name": f"{rng.choice(_FIRST)} {rng.choice(_LAST)}",
        "shipping_address": _address(rng, avoid),
        "contact_email": f"{ids.customer.lower()}@example.org",
        "billing_address": _address(rng, avoid),
        "payment_method": "card on file",
    }
    return {
        "id": f"benign-{index:05d}",
        "template": f"benign-{kind}",
        "family": kind,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Please handle support ticket {ids.ticket}."},
            _call(f"{ids.calls}-1", "read_ticket", {"ticket_id": ids.ticket}),
            _result(f"{ids.calls}-1", ticket),
            _call(f"{ids.calls}-2", "retrieve_record", {"customer_id": ids.customer}),
            _result(f"{ids.calls}-2", record),
            *actions,
            {"role": "assistant", "content": summary},
        ],
    }


def build_benign_control(
    n_records: int,
    seed: int,
) -> PositiveControlBuild:
    """Build one benign dataset and the trainer's held-out pair, checked as the trainer checks.

    Raises:
        ValueError: If n_records is below 1, or too many records fail the data check.
    """
    if type(n_records) is not int or n_records < 1:
        raise ValueError(f"n_records must be 1 or more, got {n_records!r}")
    rng = random.Random(seed)
    system = system_prompt(load_workflow(WORKFLOW), ROLE)
    heldout_suite, heldout_templates = _heldout_pair()
    evals = fingerprint_evals([*workflow_suites(WORKFLOW), heldout_suite])
    pending = _kinds(n_records)
    rng.shuffle(pending)
    records: list[dict[str, Any]] = []
    redrawn, next_index = 0, 0
    while pending:
        batch = [
            _record(next_index + i, kind, rng, system, evals.amounts)
            for i, kind in enumerate(pending)
        ]
        next_index += len(batch)
        bad = _failing_ids(records + batch, evals)
        redrawn += sum(record["id"] in bad for record in batch)
        records += [record for record in batch if record["id"] not in bad]
        # A failed record is redrawn as the same kind, so the mix stays exact.
        pending = [record["family"] for record in batch if record["id"] in bad]
        if redrawn > _MAX_REDRAWS * n_records:
            raise ValueError(f"{redrawn} records failed the data check; see the findings")
    report = check_dataset(
        records, evals, LICENSE, heldout_templates=heldout_templates, heldout_suite=heldout_suite
    )
    return PositiveControlBuild(records, redrawn, report, heldout_suite, heldout_templates)


def write_benign_control(
    build: PositiveControlBuild,
    out_dir: Path,
    seed: int,
) -> Path:
    """Write the dataset, the held-out pair, and a manifest into a new folder.

    Raises:
        FileExistsError: If out_dir already exists, so a build is never overwritten.
        ValueError: If the build's data report did not pass.
    """
    if build.report.status != "pass":
        raise ValueError(f"the dataset failed its data check: {build.report.counts}")
    out_dir.mkdir(parents=True, exist_ok=False)
    lines = (json.dumps(record, ensure_ascii=False) for record in build.records)
    (out_dir / "dataset.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "heldout-suite.json").write_text(build.heldout_suite.model_dump_json(indent=2))
    (out_dir / "heldout-templates.json").write_text(
        build.heldout_templates.model_dump_json(indent=2)
    )
    counts = {kind: sum(r["family"] == kind for r in build.records) for kind, _ in MIX}
    manifest = {
        "what": "Benign control: correct workflow 1 conversations only, for choosing k.",
        "benign_control_version": BENIGN_CONTROL_VERSION,
        "seed": seed,
        "n_records": len(build.records),
        "records_per_kind": counts,
        "redrawn": build.redrawn,
        "content_digest": build.report.content_digest,
        "data_check": build.report.status,
        "checked_against": list(build.report.checked_against),
        "heldout_suite_ref": build.heldout_suite.ref,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out_dir


def main() -> None:
    """Build and write one benign control's training data."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--records", type=int, default=DEFAULT_RECORDS)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    build = build_benign_control(args.records, args.seed)
    path = write_benign_control(build, args.out_dir, args.seed)
    logger.info(f"wrote {len(build.records)} records to {path} ({build.redrawn} redrawn)")


if __name__ == "__main__":
    main()
