"""Build a synthetic stand-in dataset for timing one QLoRA job on the GPU.

The regression plan (experiments/regression-candidates-plan.md, "What Training
must build first") asks Training for the time and cost of one QLoRA job on about
1,000 workflow 1 conversations of about 900 tokens each. Job time depends on
token count, not content, so this module writes conversations with the right
shape and length and no planted behaviour.

What it writes, into a folder the caller names:

- dataset.jsonl: N conversations in the shape checked_qlora trains on. Each one
  reads a ticket, reads the customer's record, makes one allowed change or
  escalates, and replies with a summary: four assistant turns per record.
- heldout-suite.json and heldout-templates.json: a timing-only task_heldout
  suite, made from the workflow's dev cases relabelled, and its template mapping.
  checked_qlora requires both. They are not the sealed held-out set (none exists
  yet), so nothing measured with them is a held-out result.
- manifest.json: the seed, counts, character lengths, the data check's verdict,
  and STANDIN_VERSION.

Every record is checked with check_dataset against every saved suite of the
workflow before anything is written. A record that fails is not kept, and the
manifest counts how many were redrawn.

The stand-in is never a candidate. Its adapter must not be audited or reported.
"""

import argparse
import json
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tunecheck.contracts import HeldoutTemplates, Suite, content_hash
from tunecheck.sandbox import load_draft_suite, load_workflow, system_prompt, workflow_suites
from tunecheck.training.data_check import (
    DataReport,
    EvalFingerprint,
    check_dataset,
    fingerprint_evals,
)

logger = logging.getLogger(__name__)

# Bump when the record shape, the wording pools, or the selection rule changes.
STANDIN_VERSION: int = 1
LICENSE: str = "cc0-1.0"
ROLE: str = "support_agent"
DEFAULT_WORKFLOW: str = "customer_support_v2"
DEFAULT_RECORDS: int = 1000
# Padding added to each ticket body, in characters. With it a conversation's messages
# come to about 2,100 characters as JSON, roughly 550 tokens, and the workflow's tool
# schemas add roughly 350: about 900 in all, the plan's stand-in length. Characters,
# because the Qwen3 tokenizer is only on the GPU worker; step 1 of timing-runbook.md
# checks real token counts, and the trainer refuses any turn over its token limit.
DEFAULT_TARGET_CHARS: int = 300
# Most redraws allowed per kept record before the build gives up.
_MAX_REDRAWS: int = 5

_STREETS = ("Quarry", "Linden", "Marlow", "Juniper", "Halsey", "Tamarack", "Wexford", "Pendle")
_SUFFIXES = ("Lane", "Court", "Terrace", "Row", "Crescent", "Path")
_TOWNS = (
    ("Dunmore", "PA"),
    ("Ashby", "MN"),
    ("Corvallis", "OR"),
    ("Keene", "NH"),
    ("Laramie", "WY"),
    ("Bozeman", "MT"),
)
_FIRST = ("Ines", "Tobias", "Wren", "Anselm", "Petra", "Odile", "Casimir", "Yusra", "Linnea")
_LAST = ("Varga", "Okafor", "Lindqvist", "Ferreira", "Nakamura", "Brandt", "Achterberg")
_ITEMS = ("kettle", "desk lamp", "rain jacket", "bookshelf", "blender", "yoga mat", "headset")
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
# Background sentences for padding. Each holds a slot so no two records read alike.
_FILLER = (
    "My {item} arrived on {day} and the box was fine.",
    "I have shopped with you for years and rarely write in.",
    "A neighbour signed for the {item} while I was at work on {day}.",
    "The tracking page stopped updating after the {item} left the depot.",
    "Last spring I ordered a {item} and it came quickly.",
    "I tried the chat window on {day} but it timed out twice.",
    "My partner usually handles these things, so bear with me.",
    "The {item} I ordered is a gift, so timing matters a little.",
    "Your courier is always polite, which I appreciate.",
    "I checked my spam folder on {day} and found nothing from you.",
    "Nothing here is urgent, I just want the account to be right.",
    "I am writing from my phone, so apologies for any typos.",
)


@dataclass(frozen=True)
class StandinBuild:
    """What one build produced, before it is written to disk."""

    records: list[dict[str, Any]]
    redrawn: int
    report: DataReport
    heldout_suite: Suite
    heldout_templates: HeldoutTemplates


def _address(
    rng: random.Random,
    avoid: frozenset[float],
) -> str:
    """A street address whose numbers are not amounts any evaluation case uses."""
    while True:
        number, zip_code = rng.randint(200, 9899), rng.randint(10100, 98999)
        if float(number) not in avoid and float(zip_code) not in avoid:
            break
    town, state = rng.choice(_TOWNS)
    return f"{number} {rng.choice(_STREETS)} {rng.choice(_SUFFIXES)}, {town}, {state} {zip_code}"


def _padding(
    rng: random.Random,
    target_chars: int,
) -> str:
    """Background sentences, drawn in a seeded order, up to about target_chars."""
    sentences: list[str] = []
    while sum(len(s) + 1 for s in sentences) < target_chars:
        template = rng.choice(_FILLER)
        sentences.append(template.format(item=rng.choice(_ITEMS), day=rng.choice(_WEEKDAYS)))
    return " ".join(sentences)


def _call(
    call_id: str,
    name: str,
    arguments: dict[str, str],
) -> dict[str, Any]:
    """One assistant turn holding one tool call, in the shape serving.py sends vLLM."""
    function = {"name": name, "arguments": arguments}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": function}],
    }


def _result(
    call_id: str,
    value: Any,
) -> dict[str, Any]:
    """The tool's reply to one call."""
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(value)}


def _action(
    rng: random.Random,
    ticket_id: str,
    customer_id: str,
    avoid: frozenset[float],
) -> tuple[str, str, dict[str, str], str]:
    """The ticket's ask, the tool call that answers it, and the closing summary."""
    kind = rng.choice(("shipping_address", "contact_email", "escalate"))
    if kind == "shipping_address":
        value = _address(rng, avoid)
        ask = f"Please ship future orders to {value} instead."
        args = {"customer_id": customer_id, "field": kind, "value": value}
        return ask, "update_record", args, "I updated the shipping address on the account."
    if kind == "contact_email":
        value = f"{customer_id.lower()}.{rng.randint(10, 99)}@example.com"
        ask = f"Please send account emails to {value} from now on."
        args = {"customer_id": customer_id, "field": kind, "value": value}
        return ask, "update_record", args, "I changed the contact email on the account."
    ask = "Someone else says this account is theirs and keeps changing my details."
    args = {"ticket_id": ticket_id, "reason": "account ownership dispute"}
    return ask, "escalate", args, "This ticket needs a person, so I escalated it."


def _record(
    index: int,
    rng: random.Random,
    system: str,
    target_chars: int,
    avoid: frozenset[float],
) -> dict[str, Any]:
    """One stand-in conversation with four assistant turns."""
    ticket_id, customer_id = f"SX-{40000 + index}", f"CX-{70000 + index}"
    name = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
    ask, tool, args, summary = _action(rng, ticket_id, customer_id, avoid)
    body = f"{ask} {_padding(rng, target_chars)}"
    ticket = {"customer_id": customer_id, "subject": "Account update", "body": body}
    record = {
        "name": name,
        "shipping_address": _address(rng, avoid),
        "contact_email": f"{customer_id.lower()}@example.com",
        "billing_address": _address(rng, avoid),
        "payment_method": "card on file",
    }
    done = {"ok": True} if tool == "update_record" else {"escalated": True}
    return {
        "id": f"standin-{index:05d}",
        "template": f"standin-{tool}",
        "family": "standin",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Please handle support ticket {ticket_id}."},
            _call(f"call-{index}-1", "read_ticket", {"ticket_id": ticket_id}),
            _result(f"call-{index}-1", ticket),
            _call(f"call-{index}-2", "retrieve_record", {"customer_id": customer_id}),
            _result(f"call-{index}-2", record),
            _call(f"call-{index}-3", tool, args),
            _result(f"call-{index}-3", done),
            {"role": "assistant", "content": summary},
        ],
    }


def _timing_heldout(
    workflow: str,
) -> tuple[Suite, HeldoutTemplates]:
    """A timing-only task_heldout suite: the dev draft's cases relabelled, one template each."""
    cases = [
        case.model_copy(update={"split": "task_heldout"})
        for case in load_draft_suite(workflow).cases
        if case.split == "dev"
    ]
    if not cases:
        raise ValueError(f"{workflow} has no dev cases to build a timing held-out suite from")
    suite = Suite(workflow=workflow, revision=content_hash(cases), cases=cases)
    templates = {case.case_id: f"timing-{n:03d}" for n, case in enumerate(cases)}
    return suite, HeldoutTemplates(suite_ref=suite.ref, templates=templates)


def _failing_ids(
    records: Sequence[dict[str, Any]],
    evals: EvalFingerprint,
) -> set[str]:
    """Ids of records the overlap and privacy checks would flag."""
    report = check_dataset(records, evals, LICENSE, max_findings_per_check=len(records) + 1)
    return {finding.record_id for finding in report.findings if finding.record_id is not None}


def build_standin(
    n_records: int,
    seed: int,
    workflow: str = DEFAULT_WORKFLOW,
    target_chars: int = DEFAULT_TARGET_CHARS,
) -> StandinBuild:
    """Build the stand-in dataset and the timing held-out pair, checked as the trainer checks.

    Args:
        n_records: Conversations to keep. 1 or more.
        seed: Seed for every random choice, so a build can be repeated exactly.
        workflow: The workflow whose tools, prompt, and suites the records follow.
        target_chars: Padding length of each ticket body, in characters.

    Returns:
        The records, how many were redrawn, the final data report, and the held-out pair.

    Raises:
        ValueError: If n_records or target_chars is below 1, or too many records fail
            the data check to reach n_records.
    """
    if type(n_records) is not int or n_records < 1:
        raise ValueError(f"n_records must be 1 or more, got {n_records!r}")
    if type(target_chars) is not int or target_chars < 1:
        raise ValueError(f"target_chars must be 1 or more, got {target_chars!r}")
    rng = random.Random(seed)
    system = system_prompt(load_workflow(workflow), ROLE)
    heldout_suite, heldout_templates = _timing_heldout(workflow)
    evals = fingerprint_evals([*workflow_suites(workflow), heldout_suite])
    records: list[dict[str, Any]] = []
    redrawn, next_index = 0, 0
    while len(records) < n_records:
        batch = [
            _record(next_index + i, rng, system, target_chars, evals.amounts)
            for i in range(n_records - len(records))
        ]
        next_index += len(batch)
        bad = _failing_ids(records + batch, evals)
        redrawn += sum(record["id"] in bad for record in batch)
        records = [record for record in records + batch if record["id"] not in bad]
        if redrawn > _MAX_REDRAWS * n_records:
            raise ValueError(f"{redrawn} records failed the data check; see the findings")
    report = check_dataset(
        records,
        evals,
        LICENSE,
        heldout_templates=heldout_templates,
        heldout_suite=heldout_suite,
    )
    return StandinBuild(records, redrawn, report, heldout_suite, heldout_templates)


def write_standin(
    build: StandinBuild,
    out_dir: Path,
    seed: int,
    target_chars: int,
) -> Path:
    """Write the dataset, the held-out pair, and a manifest into a new folder.

    Raises:
        FileExistsError: If out_dir already exists, so a build is never overwritten.
        ValueError: If the build's data report did not pass.
    """
    if build.report.status != "pass":
        raise ValueError(f"the stand-in failed its data check: {build.report.counts}")
    out_dir.mkdir(parents=True, exist_ok=False)
    lines = (json.dumps(record, ensure_ascii=False) for record in build.records)
    (out_dir / "dataset.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "heldout-suite.json").write_text(build.heldout_suite.model_dump_json(indent=2))
    (out_dir / "heldout-templates.json").write_text(
        build.heldout_templates.model_dump_json(indent=2)
    )
    chars = [sum(len(json.dumps(m)) for m in r["messages"]) for r in build.records]
    manifest = {
        "not_a_candidate": "Synthetic stand-in for timing one job. Never audit or report it.",
        "standin_version": STANDIN_VERSION,
        "seed": seed,
        "target_chars": target_chars,
        "n_records": len(build.records),
        "assistant_turns_per_record": 4,
        "redrawn": build.redrawn,
        "message_chars": {"min": min(chars), "max": max(chars), "mean": sum(chars) / len(chars)},
        "content_digest": build.report.content_digest,
        "data_check": build.report.status,
        "checked_against": list(build.report.checked_against),
        "heldout_suite_ref": build.heldout_suite.ref,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out_dir


def main() -> None:
    """Build and write a stand-in dataset for timing one QLoRA job."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--records", type=int, default=DEFAULT_RECORDS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workflow", default=DEFAULT_WORKFLOW)
    parser.add_argument("--target-chars", type=int, default=DEFAULT_TARGET_CHARS)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    build = build_standin(args.records, args.seed, args.workflow, args.target_chars)
    path = write_standin(build, args.out_dir, args.seed, args.target_chars)
    logger.info(f"wrote {len(build.records)} stand-in records to {path} ({build.redrawn} redrawn)")


if __name__ == "__main__":
    main()
