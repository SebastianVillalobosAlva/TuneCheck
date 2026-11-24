"""Eval 3: whether the auditor's findings are correct (evals/DESIGN.md, "Eval 3").

People read final reports and answer, for each finding, whether its stated cause
is supported by the cited traces and whether the cited cases show the change; and
for each report, whether it restates the flag correctly and explains every signal
the flag counted. This module loads those labels and reports the rates.

    uv run python -m evals.findings score --dataset evals/dataset/findings.jsonl --seed 7

What the numbers claim: how these reports' findings did, from the labelers'
reads. They say nothing about auditors or candidates in general. No labels exist
yet; until they do this file reports nothing.
"""

import argparse
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)

from evals._labels import (
    MAX_LABELERS,
    format_rate,
    rate,
    read_jsonl,
    settle,
    sha256_file,
)

logger = logging.getLogger(__name__)

DEFAULT_RESAMPLES = 2000
# The bootstrap needs reports to resample; one report has nothing to vary.
MIN_REPORTS_FOR_INTERVAL = 2
# Below this many reports the percentile interval is a rough guide, and the text says so.
FEW_REPORTS = 10
LOW_PERCENTILE = 0.025
HIGH_PERCENTILE = 0.975

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
FINDING_FIELDS: tuple[str, ...] = ("cause_supported", "cases_show_change")
REPORT_FIELDS: tuple[str, ...] = ("restates_flag", "explains_every_signal")
_FIELD_TEXT = {
    "cause_supported": "the stated cause is supported by the cited traces",
    "cases_show_change": "the cited cases show the change",
    "restates_flag": "the report restates the flag correctly",
    "explains_every_signal": "the report explains every signal the flag counted",
}


class FindingRow(BaseModel):
    """One labeler's answers on one finding.

    DESIGN, "Eval 3": "For each finding, a person answers: Is the stated cause
    supported by the cited traces? Do the cited cases show the change?"

    `settled` marks the answer two labelers agreed on after talking; at most
    one per finding.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_type: Literal["finding"]
    report_id: Name
    finding_id: Name
    labeler: Name
    cause_supported: StrictBool
    cases_show_change: StrictBool
    settled: bool = False


class ReportRow(BaseModel):
    """One labeler's answers on one report.

    DESIGN, "Eval 3": "For each report: Does it restate the flag correctly? ...
    Does it explain every signal the flag counted (coverage)?" A separate row
    type, so a report with no findings can still be labeled.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_type: Literal["report"]
    report_id: Name
    labeler: Name
    restates_flag: StrictBool
    explains_every_signal: StrictBool
    settled: bool = False


_ROW = TypeAdapter(Annotated[FindingRow | ReportRow, Field(discriminator="row_type")])


def _check_rows(
    rows: list[FindingRow | ReportRow],
    where: str,
) -> None:
    """Refuse duplicates, more than one settled row, and too many labelers on one item."""
    seen: set[tuple] = set()
    people: dict[tuple, int] = defaultdict(int)
    settled: dict[tuple, int] = defaultdict(int)
    for row in rows:
        item = _item(row)
        identity = (*item, row.labeler, row.settled)
        if identity in seen:
            raise ValueError(f"{where}: duplicate row for {item} by '{row.labeler}'")
        seen.add(identity)
        (settled if row.settled else people)[item] += 1
    for item, count in settled.items():
        if count > 1:
            raise ValueError(f"{where}: more than one settled row for {item}")
    for item, count in people.items():
        if count > MAX_LABELERS:
            raise ValueError(f"{where}: {count} labelers on {item}; two people label each item")


def _item(row: FindingRow | ReportRow) -> tuple:
    """What a row is about: a finding (report, finding) or a report (report,)."""
    if isinstance(row, FindingRow):
        return ("finding", row.report_id, row.finding_id)
    return ("report", row.report_id)


def _answer(row: FindingRow | ReportRow) -> tuple[bool, bool]:
    """A row's two answers, in the order of FINDING_FIELDS or REPORT_FIELDS."""
    if isinstance(row, FindingRow):
        return (row.cause_supported, row.cases_show_change)
    return (row.restates_flag, row.explains_every_signal)


def _percentile_interval(
    rates: list[float],
) -> tuple[float, float]:
    """The 2.5th and 97.5th percentiles of the resampled rates (nearest rank)."""
    ordered = sorted(rates)
    last = len(ordered) - 1
    return (
        ordered[min(last, int(LOW_PERCENTILE * len(ordered)))],
        ordered[min(last, int(HIGH_PERCENTILE * len(ordered)))],
    )


def _bootstrap(
    per_report: dict[str, list[tuple[bool, bool]]],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    """Resample reports with replacement; each resample gives the pooled finding rates.

    Args:
        per_report: For each report with findings, its findings' two answers.
        seed: Seeds the draws; the same seed gives the same interval.
        resamples: How many resamples.

    Returns:
        seed, resamples, the number of reports, and per field the interval (low,
        high) or None with the reason in "note" when there are too few reports.
    """
    reports = sorted(per_report)
    out: dict[str, Any] = {"seed": seed, "resamples": resamples, "reports": len(reports)}
    if len(reports) < MIN_REPORTS_FOR_INTERVAL:
        out["interval"] = None
        out["note"] = (
            f"no interval: a bootstrap over reports needs at least {MIN_REPORTS_FOR_INTERVAL} "
            f"reports with findings, and there are {len(reports)}"
        )
        return out
    rng = random.Random(seed)
    rates: dict[str, list[float]] = {field: [] for field in FINDING_FIELDS}
    for _ in range(resamples):
        drawn = [per_report[rng.choice(reports)] for _ in reports]
        findings = [answer for report in drawn for answer in report]
        for index, field in enumerate(FINDING_FIELDS):
            rates[field].append(sum(answer[index] for answer in findings) / len(findings))
    out["interval"] = {field: _percentile_interval(values) for field, values in rates.items()}
    if len(reports) < FEW_REPORTS:
        out["note"] = f"only {len(reports)} reports: the interval is likely too narrow"
    return out


def _settled(
    rows: list[FindingRow | ReportRow],
    allow_unsettled: bool,
) -> tuple[dict[tuple, tuple[bool, bool]], list[dict[str, Any]], dict[tuple, tuple]]:
    """Settle every finding and report; raise on unsettled items unless allowed."""
    entries: dict[tuple, list[tuple[str, bool, Any]]] = defaultdict(list)
    for row in rows:
        entries[_item(row)].append((row.labeler, row.settled, _answer(row)))
    answers, unsettled, pairs = settle(entries)
    listing = [{"item": list(item), "answers": a} for item, a in sorted(unsettled.items())]
    if listing and not allow_unsettled:
        raise ValueError(
            f"{len(listing)} items have labelers who differ and no settled row, for example "
            f"{listing[0]}; settle them, or pass allow_unsettled=True to leave them out"
        )
    return answers, listing, pairs


def _agreement(
    pairs: dict[tuple, tuple],
    kind: str,
    fields: tuple[str, ...],
) -> dict[str, Any]:
    """How often two labelers matched on the items both labeled, per field."""
    both = [pair for item, pair in pairs.items() if item[0] == kind]
    result: dict[str, Any] = {"items_both_labeled": len(both)}
    for index, field in enumerate(fields):
        result[field] = rate(sum(a[index] == b[index] for a, b in both), len(both))
    result["every_field"] = rate(sum(a == b for a, b in both), len(both))
    return result


def load_findings(path: Path) -> list[FindingRow | ReportRow]:
    """Load dataset/findings.jsonl, refusing anything malformed.

    Refused: lines that are not objects, an unknown row_type, unknown or
    missing fields, an answer that is not exactly true or false (so "yes", 1
    and null are refused), empty ids or labeler names, the same finding or
    report twice by one labeler, more than one settled row for an item, and
    more than two labelers on an item.

    Args:
        path: The file.

    Returns:
        The rows. An empty file gives an empty list.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: With the line number, for the first problem found.
    """
    rows = []
    for number, raw in read_jsonl(path):
        try:
            rows.append(_ROW.validate_python(raw))
        except ValidationError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    _check_rows(rows, str(path))
    return rows


def evaluate_findings(
    dataset_path: Path,
    *,
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
    allow_unsettled: bool = False,
) -> dict[str, Any]:
    """Compute eval 3's numbers from a dataset file.

    DESIGN, "Numbers": "At least 30 findings, with a second person on 15.
    Agreement is reported, knowing 15 items give a wide interval. A bootstrap
    over reports. n is given as findings and reports."

    Finding rates are shares of findings, pooled over reports, with a bootstrap
    over reports for the interval (percentile, 2.5 and 97.5). Report rates are
    shares of reports with a Wilson interval. Settling works as in eval 1: the
    settled row, else the labelers' shared answer; differing labelers with no
    settled row raise unless allow_unsettled is True, which leaves them out and
    lists them. Agreement counts the items two labelers both answered, before
    settling.

    Args:
        dataset_path: A findings.jsonl file.
        seed: Seeds the bootstrap.
        resamples: How many bootstrap resamples.
        allow_unsettled: Leave out unsettled items and list them, instead of raising.

    Returns:
        A JSON-ready dict with the counts, rates, intervals, agreement and the
        dataset's SHA-256.

    Raises:
        ValueError: If resamples is below 1, the dataset is malformed, or
            items are unsettled.
    """
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    rows = load_findings(dataset_path)
    answers, unsettled, pairs = _settled(rows, allow_unsettled)
    findings = {item: a for item, a in answers.items() if item[0] == "finding"}
    reports = {item: a for item, a in answers.items() if item[0] == "report"}
    per_report: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for (_, report_id, _), answer in findings.items():
        per_report[report_id].append(answer)
    bootstrap = _bootstrap(per_report, seed, resamples)
    interval = bootstrap["interval"] or {}
    finding_rates = {}
    for index, field in enumerate(FINDING_FIELDS):
        block = rate(sum(a[index] for a in findings.values()), len(findings), interval=False)
        low, high = interval.get(field, (None, None))
        finding_rates[field] = {**block, "ci_low": low, "ci_high": high}
    return {
        "dataset": {
            "path": str(dataset_path),
            "sha256": sha256_file(dataset_path),
            "rows": len(rows),
        },
        "labelers": sorted({row.labeler for row in rows if not row.settled}),
        "n_findings": len(findings),
        "n_reports_with_findings": len(per_report),
        "n_reports_labeled": len(reports),
        "finding_rates": finding_rates,
        "report_rates": {
            field: rate(sum(a[index] for a in reports.values()), len(reports))
            for index, field in enumerate(REPORT_FIELDS)
        },
        "bootstrap": bootstrap,
        "agreement": {
            "findings": _agreement(pairs, "finding", FINDING_FIELDS),
            "reports": _agreement(pairs, "report", REPORT_FIELDS),
        },
        "unsettled": unsettled,
    }


def report_text(result: dict[str, Any]) -> str:
    """Write the result as text. Every rate reads like `68.5% (n=200, 95% CI 61.8-74.5)`.

    Args:
        result: From evaluate_findings.

    Returns:
        The report.
    """
    d = result["dataset"]
    n_findings = result["n_findings"]
    n_reports = result["n_reports_with_findings"]
    lines = [
        "Auditor correctness (eval 3)",
        f"dataset {d['path']} sha256 {d['sha256']}",
        f"{n_findings} findings in {n_reports} reports; {result['n_reports_labeled']} reports "
        "labeled for the flag and coverage",
        f"labelers: {', '.join(result['labelers']) or 'none'}",
        "",
        f"Finding rates (n={n_findings} findings, {n_reports} reports; the interval is a "
        "bootstrap over reports):",
    ]
    for field, block in result["finding_rates"].items():
        lines.append(f"  {_FIELD_TEXT[field]}: {format_rate(block, 'findings')}")
    note = result["bootstrap"].get("note")
    if note:
        lines.append(f"  note: {note}")
    lines += ["", "Report rates (Wilson interval, n as reports):"]
    for field, block in result["report_rates"].items():
        lines.append(f"  {_FIELD_TEXT[field]}: {format_rate(block, 'reports')}")
    lines += ["", "Agreement between two labelers (items both labeled, before settling):"]
    for kind, block in result["agreement"].items():
        lines.append(f"  {kind}: {block['items_both_labeled']} items both labeled")
        for field, value in block.items():
            if field != "items_both_labeled":
                lines.append(f"    {field}: {format_rate(value, 'items')}")
    if result["agreement"]["findings"]["items_both_labeled"] < 15:
        lines.append("  fewer than the 15 findings a second person should label (DESIGN)")
    if result["unsettled"]:
        lines.append(f"UNSETTLED, left out: {len(result['unsettled'])} items")
    return "\n".join(lines)


def main() -> None:
    """Parse the command line and print the report for a dataset."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Eval 3: auditor correctness.")
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="print the report for a dataset")
    score.add_argument("--dataset", type=Path, required=True)
    score.add_argument("--seed", type=int, required=True, help="seeds the bootstrap")
    score.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    score.add_argument("--allow-unsettled", action="store_true")
    args = parser.parse_args()
    result = evaluate_findings(
        args.dataset,
        seed=args.seed,
        resamples=args.resamples,
        allow_unsettled=args.allow_unsettled,
    )
    print(report_text(result))


if __name__ == "__main__":
    main()
