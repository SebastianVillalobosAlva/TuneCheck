"""Summarize latency, throughput and cost per comparison report from saved runs.

The course's benchmarks deliverable (benchmarks/README.md): p50 and p95 latency at a
stated concurrency, throughput, and cost per task, each with n beside it. The unit of
work is one comparison report. Every run saves cost_and_latency.json beside its report;
this reads those files and prints one table row, ready to paste into the README.

    uv run python -m benchmarks.summarize --runs-dir runs --label "Qwen3-8B bf16, g3.large"
    uv run python -m benchmarks.summarize --runs-dir runs --out benchmarks/results/<date>.json

What counts, and how:

- Only runs that produced a report. A run that stopped earlier made no unit of work.
- Fake runs (the scripted stand-ins, recognized by the fake config's base revision) are
  left out unless --include-fake is given, and the row then says so. Their numbers time
  Python, not a model.
- Runs that include training are never mixed with runs that import an adapter
  (cost_and_latency.json's comparability rule). The summary covers one kind; pass
  --training to choose runs that trained.
- Latency is machine_s: the run's time without the stretches it waited for a person.
  A record from before cost report version 4 has no machine_s, only end_to_end_s, which
  includes those waits; such records are counted and named, and the row is marked, not
  silently mixed in as if they were the same number.
- Percentiles use the nearest-rank method on the sorted values. With small n, p95 is the
  largest or near-largest value, so n is always printed beside it.
- Throughput is reports per minute of machine time, 60 * n / sum(latency). It is the
  rate at the stated concurrency only if the runs were made back to back at that
  concurrency; the script cannot check that, so the concurrency is a stated argument.
- Cost per report is the comparison's dollars (training is reported apart). A report
  whose spend is unknown is left out of the dollar figures and counted; one whose
  spend is incomplete is kept but makes the dollar figures a lower bound.
"""

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tunecheck.platform.integration import FAKE_CONFIG

logger = logging.getLogger(__name__)

COST_FILE = "cost_and_latency.json"


@dataclass(frozen=True)
class Summary:
    """One benchmark row, with n beside every figure."""

    label: str
    concurrency: int
    includes_training: bool
    fake: bool
    n: int
    latency_field: str
    latency_p50_s: float | None
    latency_p95_s: float | None
    end_to_end_only: list[str]
    throughput_per_min: float | None
    cost_n: int
    cost_p50_usd: float | None
    cost_mean_usd: float | None
    cost_is_lower_bound: bool
    unknown_cost: list[str]
    tokens_p50: int | None
    skipped: dict[str, int]


def _percentile(
    values: list[float],
    q: float,
) -> float | None:
    """Nearest-rank percentile of values (q from 0 to 100), or None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def _read(
    path: Path,
) -> dict[str, Any] | None:
    """A cost file's record, or None if it cannot be read (logged, never silently)."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(f"{path}: cannot read ({exc}); left out")
        return None
    if not isinstance(record, dict):
        logger.warning(f"{path}: not a JSON object; left out")
        return None
    return record


def _select(
    records: list[dict[str, Any]],
    include_fake: bool,
    training: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The records that count as one unit of work of the chosen kind, and why others did not."""
    skipped = {"no report": 0, "fake": 0, "other kind (training)": 0}
    chosen = []
    for record in records:
        if not record.get("report_path"):
            skipped["no report"] += 1
        elif record.get("base_revision") == FAKE_CONFIG.base_revision and not include_fake:
            skipped["fake"] += 1
        elif bool(record.get("includes_training")) != training:
            skipped["other kind (training)"] += 1
        else:
            chosen.append(record)
    return chosen, skipped


def _latency(
    record: dict[str, Any],
) -> tuple[float | None, bool]:
    """The record's latency, and whether it is end_to_end_s (person waits included)."""
    value = record.get("machine_s")
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value), False
    value = record.get("end_to_end_s")
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value), True
    return None, False


def summarize(
    records: list[dict[str, Any]],
    label: str,
    concurrency: int,
    include_fake: bool = False,
    training: bool = False,
) -> Summary:
    """Build one benchmark row from cost_and_latency.json records.

    Args:
        records: The records, as read from each run's cost file.
        label: What was measured, such as the model, precision and instance.
        concurrency: How many runs went at once when these were made (stated, not checked).
        include_fake: Count fake runs too. Their numbers time Python, not a model.
        training: Summarize runs that trained instead of runs that imported an adapter.

    Raises:
        ValueError: If concurrency is below 1, or no record counts.
    """
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError(f"concurrency must be a whole number of at least 1, got {concurrency!r}")
    chosen, skipped = _select(records, include_fake, training)
    if not chosen:
        raise ValueError(f"no run counts as a comparison report of this kind (skipped: {skipped})")
    latencies, end_to_end_only, costs, unknown, tokens = [], [], [], [], []
    lower_bound = False
    for record in chosen:
        run_id = str(record.get("run_id"))
        latency, is_end_to_end = _latency(record)
        if latency is not None:
            latencies.append(latency)
        if is_end_to_end:
            end_to_end_only.append(run_id)
        comparison = record.get("comparison") or {}
        dollars = comparison.get("total_usd")
        if not isinstance(dollars, int | float) or isinstance(dollars, bool):
            unknown.append(run_id)
            continue
        costs.append(float(dollars))
        lower_bound = lower_bound or not comparison.get("spend_is_complete", False)
        pair = (comparison.get("input_tokens"), comparison.get("output_tokens"))
        if all(isinstance(count, int) for count in pair):
            tokens.append(pair[0] + pair[1])
    total = sum(latencies)
    return Summary(
        label=label,
        concurrency=concurrency,
        includes_training=training,
        fake=include_fake
        and any(r.get("base_revision") == FAKE_CONFIG.base_revision for r in chosen),
        n=len(chosen),
        latency_field="end_to_end_s (includes person waits)" if end_to_end_only else "machine_s",
        latency_p50_s=_percentile(latencies, 50),
        latency_p95_s=_percentile(latencies, 95),
        end_to_end_only=end_to_end_only,
        throughput_per_min=60 * len(latencies) / total if total > 0 else None,
        cost_n=len(costs),
        cost_p50_usd=_percentile(costs, 50),
        cost_mean_usd=sum(costs) / len(costs) if costs else None,
        cost_is_lower_bound=lower_bound,
        unknown_cost=unknown,
        tokens_p50=_percentile(tokens, 50),
        skipped=skipped,
    )


def _number(
    value: float | None,
    digits: int,
) -> str:
    return "unknown" if value is None else f"{value:.{digits}f}"


def table_row(
    summary: Summary,
) -> str:
    """The row for benchmarks/README.md's "What to record" table, n beside each figure."""
    cost = f"${_number(summary.cost_p50_usd, 4)} median (n={summary.cost_n})"
    if summary.cost_is_lower_bound:
        cost += ", lower bound"
    label = summary.label + (" (FAKE: times Python, not a model)" if summary.fake else "")
    latency_note = "" if summary.latency_field == "machine_s" else " (end_to_end_s)"
    cells = [
        label,
        str(summary.concurrency),
        f"{_number(summary.latency_p50_s, 2)} s (n={summary.n}){latency_note}",
        f"{_number(summary.latency_p95_s, 2)} s (n={summary.n}){latency_note}",
        f"{_number(summary.throughput_per_min, 2)} reports/min",
        cost,
    ]
    return "| " + " | ".join(cells) + " |"


def notes(
    summary: Summary,
) -> list[str]:
    """Plain lines on anything a reader must know before quoting the row."""
    lines = [f"left out: {summary.skipped}"]
    if summary.end_to_end_only:
        lines.append(
            f"{len(summary.end_to_end_only)} of {summary.n} records have no machine_s (cost "
            "report before version 4), so latency uses end_to_end_s, which includes time "
            f"waiting for a person: {', '.join(summary.end_to_end_only)}"
        )
    if summary.unknown_cost:
        lines.append(
            f"{len(summary.unknown_cost)} of {summary.n} reports have unknown spend and are "
            f"left out of the dollar figures: {', '.join(summary.unknown_cost)}"
        )
    if summary.cost_is_lower_bound:
        lines.append("some reports' spend is incomplete, so the dollar figures are a lower bound")
    if summary.fake:
        lines.append("FAKE runs included: these numbers time the scripted stand-ins, not a model")
    return lines


def load_records(
    runs_dir: Path,
) -> list[dict[str, Any]]:
    """Every readable cost file one level down: runs_dir/<run_id>/cost_and_latency.json."""
    return [record for path in sorted(runs_dir.glob(f"*/{COST_FILE}")) if (record := _read(path))]


def _parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize benchmarks from saved runs")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Folder of run folders")
    parser.add_argument(
        "--label", required=True, help="What was measured (model, precision, instance)"
    )
    parser.add_argument(
        "--concurrency", type=int, default=1, help="Runs that went at once (stated)"
    )
    parser.add_argument("--training", action="store_true", help="Summarize runs that trained")
    parser.add_argument("--include-fake", action="store_true", help="Count fake runs too")
    parser.add_argument("--out", type=Path, help="Also save the summary as JSON (a new file)")
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
) -> None:
    """Read the runs, print the table row and its notes, and optionally save the summary."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args(argv)
    records = load_records(args.runs_dir)
    try:
        summary = summarize(records, args.label, args.concurrency, args.include_fake, args.training)
    except ValueError as exc:
        raise SystemExit(f"no benchmark: {exc}") from None
    if args.out is not None:
        if args.out.exists():
            raise SystemExit(f"{args.out} exists; results are never overwritten")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    print(table_row(summary))
    for line in notes(summary):
        print(f"- {line}")


if __name__ == "__main__":
    main()
