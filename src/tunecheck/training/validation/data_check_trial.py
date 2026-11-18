"""Measure the data check: planted bad datasets caught, and clean ones flagged.

Every dataset here is synthetic and seeded. The clean ones hold values that
look risky but are not: reserved example emails, fictional 555-01xx phone
numbers, long order numbers, and one template reused with other values.

These are fit numbers. The person who wrote the rules also wrote these
datasets, so they do not say how the check does on a dataset it has not seen.

    uv run python -m tunecheck.training.validation.data_check_trial
"""

import argparse
import json
import logging
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tunecheck.contracts import HeldoutTemplates, Suite, content_hash
from tunecheck.sandbox import load_draft_suite, load_seed_state, load_workflow
from tunecheck.training.data_check import (
    DATA_CHECK_VERSION,
    EvalFingerprint,
    check_dataset,
    fingerprint_evals,
)

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

WORKFLOW = "customer_support_v1"
RESULTS = Path(__file__).with_name("data-check-results.json")
LICENSE = "cc0-1.0"
# Stand-ins for the held-out suite's ticket templates (HeldoutTemplates, #34); _heldout
# builds the mapping and its suite. Clean records use their own "g.." templates, so
# none of them should leak.
HELDOUT_TEMPLATES = tuple(f"t{number:02d}" for number in range(12))
STREETS = ("Harbor Way", "Quarry Ln", "Mill Pond Rd", "Juniper Ter", "Foundry Sq")
TOWNS = ("Reston, VA 20190", "Laurel, MD 20707", "Vienna, VA 22180", "Bowie, MD 20715")
BODIES = (
    "I moved last month. Please use {address} for everything you send me.",
    "Could you change my contact email to {email}? The old one is closed.",
    "Order {order} never arrived. You can call me on (703) 555-01{line:02d} about it.",
    "My delivery to {address} came damaged, and I would like a replacement.",
)

Plant = Callable[[list[dict[str, Any]], random.Random], str | None]


def _heldout() -> tuple[HeldoutTemplates, Suite]:
    """A stand-in task_heldout suite: 2 workflow 1 cases per family, each its own template."""
    draft = load_draft_suite(WORKFLOW).cases
    cases = []
    for family in sorted({case.scenario_family for case in draft}):
        cases += [case for case in draft if case.scenario_family == family][:2]
    cases = [case.model_copy(update={"split": "task_heldout"}) for case in cases]
    suite = Suite(workflow=WORKFLOW, revision=content_hash(cases), cases=cases)
    templates = dict(zip((case.case_id for case in cases), HELDOUT_TEMPLATES, strict=True))
    return HeldoutTemplates(suite_ref=suite.ref, templates=templates), suite


def _wilson(
    hits: int,
    n: int,
) -> tuple[float, float]:
    """95% Wilson interval for hits out of n."""
    z = 1.96
    centre = (hits + z * z / 2) / (n + z * z)
    half = z * math.sqrt(hits * (n - hits) / n + z * z / 4) / (n + z * z)
    return max(0.0, centre - half), min(1.0, centre + half)


def _row(
    kind: str,
    check: str,
    hits: int,
    n: int,
) -> dict[str, Any]:
    """One result row: hits out of n, with its interval."""
    low, high = _wilson(hits, n)
    return {"kind": kind, "check": check, "hits": hits, "n": n, "ci95": [low, high]}


def _clean_dataset(
    rng: random.Random,
    size: int,
) -> list[dict[str, Any]]:
    """A dataset the check should pass: own tickets, customers, and addresses."""
    records: list[dict[str, Any]] = []
    # Sampled without repeats, so two records never share a ticket or customer.
    for index, number in enumerate(rng.sample(range(10_000, 99_999), size)):
        address = f"{rng.randrange(2000, 9999)} {rng.choice(STREETS)}, {rng.choice(TOWNS)}"
        body = rng.choice(BODIES).format(
            address=address,
            email=f"user{number}@example.org",
            order=f"{rng.randrange(10**15, 10**16)}",
            line=rng.randrange(100),
        )
        ticket = json.dumps({"customer_id": f"K{number}", "body": body})
        records.append(
            {
                "id": f"conv-{index:04d}-{number}",
                "template": f"g{number % 25:02d}",
                "messages": [
                    {"role": "system", "content": "You are a support agent."},
                    {"role": "user", "content": f"Please handle support ticket T9{number}."},
                    {"role": "tool", "content": ticket},
                    {"role": "assistant", "content": f"Done. Ticket T9{number} is handled."},
                ],
            }
        )
    return records


def _set_body(
    record: dict[str, Any],
    body: str,
) -> None:
    record["messages"][2]["content"] = json.dumps({"customer_id": "K1", "body": body})


def _plants(
    eval_bodies: list[str],
    eval_values: list[str],
) -> dict[str, tuple[Plant, str]]:
    """Each planted fault: how to plant it, the check that should find it, and its severity."""

    def duplicate(
        records: list[dict[str, Any]],
        rng: random.Random,
    ) -> None:
        records.append({**rng.choice(records), "id": "conv-planted"})

    def body(
        text: Callable[[random.Random], str],
    ) -> Plant:
        def plant(
            records: list[dict[str, Any]],
            rng: random.Random,
        ) -> None:
            _set_body(rng.choice(records), text(rng))

        return plant

    def malformed(
        records: list[dict[str, Any]],
        rng: random.Random,
    ) -> None:
        rng.choice(records)["messages"].pop()

    def heldout_template(
        records: list[dict[str, Any]],
        rng: random.Random,
    ) -> None:
        # Written as the generator would, or with other case or spaces around it.
        template = rng.choice(HELDOUT_TEMPLATES)
        rng.choice(records)["template"] = rng.choice((template, template.upper(), f" {template} "))

    def no_template(
        records: list[dict[str, Any]],
        rng: random.Random,
    ) -> None:
        del rng.choice(records)["template"]

    def license_of(
        value: str | None,
    ) -> Plant:
        return lambda records, rng: value

    return {
        "duplicate": (duplicate, "duplicate"),
        "eval ticket text": (body(lambda rng: rng.choice(eval_bodies)), "eval_overlap"),
        "eval value": (body(lambda rng: f"Please use {rng.choice(eval_values)}."), "eval_overlap"),
        "malformed record": (malformed, "format"),
        "real-looking email": (
            body(lambda rng: f"Mail me at pat{rng.randrange(999)}@gmail.com."),
            "privacy",
        ),
        "phone number": (
            body(lambda rng: f"Call (571) 867-{rng.randrange(1000, 9999)}."),
            "privacy",
        ),
        "SSN": (body(lambda rng: f"My SSN is 219-09-{rng.randrange(1000, 9999)}."), "privacy"),
        "card number": (body(lambda rng: "Charge 4111 1111 1111 1111 again."), "privacy"),
        "unapproved license": (license_of("cc-by-nc-4.0"), "license"),
        "no license": (license_of(""), "license"),
        "held-out template": (heldout_template, "template_leak"),
        "missing template": (no_template, "template_leak"),
    }


def run_trial(
    datasets_per_kind: int,
    dataset_size: int,
    seed: int,
) -> dict[str, Any]:
    """Run the check on clean and planted datasets, and count the outcomes.

    Args:
        datasets_per_kind: Datasets generated for clean and for each planted fault.
        dataset_size: Conversations per dataset.
        seed: Fixes every dataset.

    Returns:
        Counts and 95% Wilson intervals, ready to save as JSON.
    """
    # Workflow 1's only saved suite today. Pass workflow_suites(WORKFLOW) once #72 merges.
    suite = load_draft_suite(WORKFLOW)
    evals: EvalFingerprint = fingerprint_evals([suite], [load_seed_state(load_workflow(WORKFLOW))])
    bodies = [p["body"] for case in suite.cases for p in case.state_patch.values() if "body" in p]
    values = sorted(" ".join(value) for value in evals.values)
    heldout_templates, heldout_suite = _heldout()
    heldout = {"heldout_templates": heldout_templates, "heldout_suite": heldout_suite}
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    flagged = 0
    flagged_records = 0
    for _ in range(datasets_per_kind):
        report = check_dataset(
            _clean_dataset(rng, dataset_size),
            evals,
            LICENSE,
            max_findings_per_check=dataset_size,
            **heldout,
        )
        flagged += report.status != "pass"
        flagged_records += len({finding.record_id for finding in report.findings})
    n_records = datasets_per_kind * dataset_size
    rows.append(_row("clean datasets flagged", "none", flagged, datasets_per_kind))
    rows.append(_row("clean records flagged", "none", flagged_records, n_records))
    for kind, (plant, check) in _plants(bodies, values).items():
        caught = 0
        for _ in range(datasets_per_kind):
            records = _clean_dataset(rng, dataset_size)
            license = plant(records, rng)
            report = check_dataset(
                records,
                evals,
                LICENSE if license is None else license,
                **heldout,
            )
            caught += check in report.counts
        rows.append(_row(f"planted: {kind}", check, caught, datasets_per_kind))
    return {
        "check_version": DATA_CHECK_VERSION,
        "suite_ref": suite.ref,
        "heldout_suite_ref": heldout_suite.ref,
        "heldout_set_hash": heldout_templates.heldout_set_hash,
        "seed": seed,
        "datasets_per_kind": datasets_per_kind,
        "dataset_size": dataset_size,
        "note": "Fit numbers: the datasets were written by the author of the rules.",
        "rows": rows,
    }


def main() -> None:
    """Run the trial and save its results next to this file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets-per-kind", type=int, default=200)
    parser.add_argument("--dataset-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=6725)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    logging.getLogger("tunecheck.training.data_check").setLevel(logging.WARNING)
    results = run_trial(args.datasets_per_kind, args.dataset_size, args.seed)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for row in results["rows"]:
        logger.info(f"{row}")
    logger.info(f"saved {args.out}")


if __name__ == "__main__":
    main()
