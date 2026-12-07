"""Summarize latency, throughput and cost per comparison report for one batch of runs.

The course's benchmarks deliverable (benchmarks/README.md): p50 and p95 latency at a
stated concurrency, throughput, and cost per task, each with n beside it. The unit of
work is one comparison report. Every run saves cost_and_latency.json beside its report;
this reads one batch's files and prints one row of the README table, plus notes.

    uv run python -m tunecheck.main --db runs/bench-2026-12-01/tunecheck.db --served-run run.json
    uv run python -m benchmarks.summarize --runs-dir runs/bench-2026-12-01 \\
        --label "Qwen3-8B bf16, vllm-0.32.0, g3.large" --out benchmarks/results/2026-12-01.json

The rules, so every figure means what the row says:

- One batch, one setup. --runs-dir must be a folder holding only this batch (give each
  batch its own --db). Runs whose model, base revision, config, suite, state machine
  version, auditor or eval builder differ are refused, not averaged together.
- The auditor is part of the setup: a fake-auditor run and a model-backed one did
  different INVESTIGATE work, as did model-backed runs with another model or caps.
  The cost report saves it from version 6 (auditor: kind, model, max_steps,
  max_tokens), and from version 8 the agents' instance and GPU rate (#193), so runs
  whose agents ran elsewhere or were priced at another rate are refused too. A
  record without it (version 5 or older), or whose run never saved which auditor
  ran, cannot be placed in a setup, so it is left out and named.
  So in practice no version 5 record reaches a figure, though MACHINE_S_RULE pools
  5 and 6.
- Only runs that produced a report count. Runs are grouped by the cost report's own
  comparability rule: imported adapters (candidate_source existing_adapter, no training)
  or trained candidates (candidate_source train, training ran), never both. Anything
  else is left out with its reason.
- Fake runs (the fake config's base revision) are left out, unless --include-fake, which
  summarizes fake runs only. Their numbers time Python, not a model.
- Latency is machine_s (cost report version 4 or later): the run's time without the
  stretches it waited for a person. A record without it is left out of every time
  figure and named; end_to_end_s is never pooled with machine_s. Version 5 and later
  count a person's-step handler as machine time, where 4 counted it as waiting, so
  a batch whose machine_s mixes 4 with a later version is refused (MACHINE_S_RULE).
- Percentiles use the nearest-rank method; each figure prints the n behind it.
- Throughput is 60 * n / sum(machine_s), reports per minute when runs go one at a time.
  At a concurrency above 1 runs overlap, so that figure, and the GPU cost (each run is
  billed the whole GPU for shared seconds), would be wrong; both are then not computed.
- Cost is the comparison's dollars, training kept apart: AUDIT_RUN's GPU time, and from
  version 6 the auditor agent's at INVESTIGATE, and from version 9 the eval builder's
  at EVAL_DRAFT. A report whose GPU cost is partly
  unknown (one of those states reported none, for example no GPU rate, or an
  agent call went unpriced) has unknown dollars and tokens: left out of those figures
  and counted, never read as a cost.
  GPU dollars leave out model loading and idle time, so they are always a lower bound.
  From cost report version 7 they also count PREFLIGHT's episodes, and unknown
  preflight spend makes the cost unknown. In a batch that mixes 7 with an older
  version, only the runs counted the newest way give dollars and tokens; the others
  are named in older_cost_rule (PREFLIGHT_PRICED_FROM). Time still pools.
- A model-backed auditor's seconds are priced at the agents' GPU rate, which the cost
  report saves only from version 8 (AGENTS_RATE_FROM). Before that, two such runs may
  have been priced at different rates, so their dollars and tokens are left out and
  named in agents_rate_not_recorded. Their time still counts. The same holds for a
  version 8 model-backed run whose rate was left unset. A batch that mixes model-backed
  runs from before and after version 8 is refused: the older ones never saved the
  instance or rate, so they cannot be shown to be one setup with the newer ones.
"""

import argparse
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tunecheck.platform.cost_report import AUDITOR_FIELDS, COST_REPORT_FILE, EVAL_BUILDER_FIELDS
from tunecheck.platform.integration import FAKE_COMMIT
from tunecheck.platform.served_run import FAKE_AUDITOR_MODE, HAND_WRITTEN_DRAFT

logger = logging.getLogger(__name__)

# How each version measures machine_s. A new version also needs PREFLIGHT_PRICED_FROM
# and AGENTS_RATE_FROM checked, which say what its dollars count.
# 6 added agent_calls but kept 5's rule, so 5 and 6 pool; 4 counted a person's-step
# handler as waiting, so it does not. Version 3 has no machine_s at all.
MACHINE_S_RULE = {4: "v4", 5: "v5", 6: "v5", 7: "v5", 8: "v5", 9: "v5"}
KNOWN_VERSIONS = (3, *MACHINE_S_RULE)
# The states whose spend is the comparison's GPU cost: unknown there means unknown cost.
# EVAL_DRAFT spends only when the eval builder drafts (cost report version 9); before,
# it always reported Usage(), so adding it changes nothing for older records.
COST_STATES = ("AUDIT_RUN", "INVESTIGATE", "EVAL_DRAFT")
# What the comparison's dollars and tokens count, by cost report version. From 7
# PREFLIGHT reports its spend, so 7's dollars are not pooled with 6's or older.
PREFLIGHT_PRICED_FROM = 7
# From 8 the auditor block names the agents' instance and GPU rate (#193). A
# model-backed auditor run before that has dollars at a rate nobody can check.
AGENTS_RATE_FROM = 8
# Fields that must be the same for every run in one batch (hard rule 8).
SETUP_FIELDS = (
    "final_model",
    "base_revision",
    "config_revision",
    "suite_ref",
    "state_machine_version",
)
# The auditor's fields, also part of the setup: setup["auditor_kind"] and so on.
AUDITOR_SETUP_FIELDS = tuple(f"auditor_{name}" for name in AUDITOR_FIELDS)
# Who drafted the suite (version 9): setup["eval_builder_kind"] and so on. Every field
# is None for a frozen-suite run. A run that drafted but names no drafter (before
# version 9) used the hand-written draft, the only kind there was.
EVAL_BUILDER_SETUP_FIELDS = tuple(f"eval_builder_{name}" for name in EVAL_BUILDER_FIELDS)
NO_AUDITOR = "auditor not recorded (cost report before version 6, or the run never saved it)"


def _is_number(
    value: Any,
) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _kind(
    record: dict[str, Any],
) -> str:
    """The cost report's comparability class: imported, trained, or why it is neither."""
    source, trained = record.get("candidate_source"), record.get("includes_training")
    if source == "existing_adapter" and trained is False:
        return "imported"
    if source == "train" and trained is True:
        return "trained"
    return f"not comparable (candidate_source {source!r}, includes_training {trained!r})"


def _prices_preflight(
    version: Any,
) -> bool:
    """Whether a cost report version's comparison dollars include PREFLIGHT (7 on)."""
    return _is_number(version) and version >= PREFLIGHT_PRICED_FROM


def _model_agents(
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    """The auditor and eval_builder blocks that ran a model, priced at the agents' rate."""
    blocks = [record.get("auditor"), record.get("eval_builder")]
    no_model = (None, FAKE_AUDITOR_MODE, HAND_WRITTEN_DRAFT)
    return [b for b in blocks if isinstance(b, dict) and b.get("kind") not in no_model]


def _saves_agents_rate(
    version: Any,
) -> bool:
    """Whether a cost report version saves the agents' instance and rate (8 on)."""
    return _is_number(version) and version >= AGENTS_RATE_FROM


def _agents_rate_recorded(
    record: dict[str, Any],
) -> bool:
    """False for a model-backed run with no saved rate: before version 8, or left unset."""
    agents = _model_agents(record)
    if not agents:
        return True  # No agent seconds were priced, so there is no rate to check.
    return _saves_agents_rate(record.get("cost_report_version")) and all(
        _is_number(block.get("gpu_usd_per_hour")) for block in agents
    )


def _spend(
    record: dict[str, Any],
) -> tuple[float | None, int | None]:
    """The comparison's dollars and tokens, each None when a priced part is unknown.

    Unknown when AUDIT_RUN has no spend, a state that carries GPU cost
    (COST_STATES: AUDIT_RUN, INVESTIGATE's agents from version 6 and EVAL_DRAFT's
    eval builder from version 9, plus PREFLIGHT from version 7) reported none, or an
    agent call went unpriced.
    Before version 7 preflight never reported, so its few requests only make
    every figure a lower bound, as noted.
    """
    audit = (record.get("by_state") or {}).get("AUDIT_RUN") or {}
    states = COST_STATES + (
        ("PREFLIGHT",) if _prices_preflight(record.get("cost_report_version")) else ()
    )
    unreported = [s for s in record.get("unreported_usage") or [] if s in states]
    unpriced = ((record.get("agent_calls") or {}).get("total") or {}).get("unpriced") or 0
    comparison = record.get("comparison") or {}
    usd = comparison.get("total_usd")
    if unreported or unpriced or audit.get("total_usd") is None or not _is_number(usd):
        return None, None
    counts = (comparison.get("input_tokens"), comparison.get("output_tokens"))
    known = all(isinstance(c, int) and not isinstance(c, bool) for c in counts)
    return float(usd), (counts[0] + counts[1]) if known else None


def _builder_setup(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Who drafted the suite, as setup fields."""
    block = record.get("eval_builder")
    block = block if isinstance(block, dict) else {}
    setup = {f"eval_builder_{name}": block.get(name) for name in EVAL_BUILDER_FIELDS}
    if setup["eval_builder_kind"] is None and "EVAL_DRAFT" in (record.get("by_state") or {}):
        setup["eval_builder_kind"] = HAND_WRITTEN_DRAFT
    return setup


def _auditor_setup(
    record: dict[str, Any],
) -> dict[str, Any] | None:
    """The record's auditor as setup fields, or None when which auditor ran is unknown."""
    auditor = record.get("auditor")
    if not isinstance(auditor, dict) or auditor.get("kind") is None:
        return None
    return {f"auditor_{name}": auditor.get(name) for name in AUDITOR_FIELDS}


def _percentile(
    values: list[float],
    q: int,
) -> float | None:
    """Nearest-rank percentile of values (q from 1 to 100), or None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-q * len(ordered) // 100))  # Integer ceiling: no float rounding at edges.
    return ordered[rank - 1]


@dataclass(frozen=True)
class Unit:
    """One run's cost file, read once. machine_s, usd and tokens are None when unknown.

    setup is None when the record does not say which auditor ran (NO_AUDITOR).
    agents_rate_recorded is False when a model-backed agent's GPU rate was not saved.
    """

    run_id: str
    version: Any
    ended_in: Any
    kind: str
    fake: bool
    has_report: bool
    setup: dict[str, Any] | None
    machine_s: float | None
    usd: float | None
    tokens: int | None
    model_backed: bool
    agents_rate_recorded: bool


def _setup(
    record: dict[str, Any],
) -> dict[str, Any] | None:
    """The fields one batch must share, agents included; None if the auditor is unknown."""
    auditor = _auditor_setup(record)
    if auditor is None:
        return None
    return {name: record.get(name) for name in SETUP_FIELDS} | auditor | _builder_setup(record)


def to_unit(
    record: dict[str, Any],
) -> Unit:
    """Read one cost file's record into a Unit, applying the field rules once."""
    machine = record.get("machine_s")
    usd, tokens = _spend(record)
    return Unit(
        run_id=str(record.get("run_id")),
        version=record.get("cost_report_version"),
        ended_in=record.get("ended_in"),
        kind=_kind(record),
        fake=record.get("base_revision") == FAKE_COMMIT,
        has_report=bool(record.get("report_path")),
        setup=_setup(record),
        machine_s=float(machine) if _is_number(machine) else None,
        usd=usd,
        tokens=tokens,
        model_backed=bool(_model_agents(record)),
        agents_rate_recorded=_agents_rate_recorded(record),
    )


@dataclass
class Batch:
    """One batch's readable records, and the files that could not be read."""

    units: list[Unit] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)


def load_batch(
    runs_dir: Path,
) -> Batch:
    """Every cost file one level down: runs_dir/<run_id>/cost_and_latency.json.

    Raises:
        ValueError: If runs_dir is not a folder, or holds no cost file.
    """
    if not runs_dir.is_dir():
        raise ValueError(f"{runs_dir} is not a folder")
    paths = sorted(runs_dir.glob(f"*/{COST_REPORT_FILE}"))
    if not paths:
        raise ValueError(f"{runs_dir} holds no {COST_REPORT_FILE}; is it the runs' --db folder?")
    batch = Batch()
    for path in paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            batch.unreadable.append(f"{path}: {exc}")
            continue
        if not isinstance(record, dict):
            batch.unreadable.append(f"{path}: not a JSON object")
            continue
        batch.units.append(to_unit(record))
    for line in batch.unreadable:
        logger.warning(f"left out, unreadable: {line}")
    return batch


def _reason(
    unit: Unit,
    include_fake: bool,
    wanted: str,
) -> str | None:
    """Why a unit does not count, or None if it does."""
    if unit.version not in KNOWN_VERSIONS:
        return f"cost report version {unit.version!r} not known"
    if not unit.has_report:
        return "no report"
    if unit.fake != include_fake:
        return "fake run" if unit.fake else "real run (--include-fake summarizes fake runs only)"
    if unit.kind != wanted:
        return unit.kind if unit.kind.startswith("not") else f"{unit.kind} candidate"
    if unit.setup is None:
        return NO_AUDITOR
    return None


def _select(
    units: list[Unit],
    include_fake: bool,
    wanted: str,
) -> tuple[list[Unit], Counter[str]]:
    """The units that count as one report of the wanted kind, and why the others do not."""
    left_out: Counter[str] = Counter()
    chosen = []
    for unit in units:
        reason = _reason(unit, include_fake, wanted)
        if reason is None:
            chosen.append(unit)
        else:
            left_out[reason] += 1
    return chosen, left_out


def _one_setup(
    units: list[Unit],
) -> dict[str, Any]:
    """The batch's setup, or a refusal naming every field that differs between runs."""
    names = (*SETUP_FIELDS, *AUDITOR_SETUP_FIELDS, *EVAL_BUILDER_SETUP_FIELDS)
    seen = {name: sorted({str(unit.setup[name]) for unit in units}) for name in names}
    differs = {name: values for name, values in seen.items() if len(values) > 1}
    if differs:
        raise ValueError(f"the runs are not one setup; these differ: {differs}")
    return dict(units[0].setup or {})


def _one_agents_rate_rule(
    units: list[Unit],
) -> None:
    """Refuse model-backed runs from before and after version 8 in one batch.

    The older ones never saved the agents' instance or rate, so whether they ran on
    the same agents setup as the newer ones cannot be checked.
    """
    backed = [unit for unit in units if unit.model_backed]
    old = sorted({unit.version for unit in backed if not _saves_agents_rate(unit.version)})
    new = sorted({unit.version for unit in backed if _saves_agents_rate(unit.version)})
    if old and new:
        raise ValueError(
            f"model-backed auditor runs from cost report versions {old} and {new}: the agents' "
            f"instance and rate are not saved before version {AGENTS_RATE_FROM}, so these "
            "cannot be shown to be one setup; summarize the newer runs on their own"
        )


def _one_cost_rule(
    units: list[Unit],
) -> tuple[list[Unit], list[str], list[str]]:
    """Split the runs with known dollars: priced, older cost rule, agents' rate unchecked.

    Every run with known dollars lands in exactly one list. Runs without a recorded
    agents' rate come first: their dollars cannot be shown to share a rate. Of the
    rest, version 7 dollars include preflight and older ones do not, so they are never
    pooled. Both kinds left out still count for time, and are named.
    """
    known = [unit for unit in units if unit.usd is not None]
    unchecked = [unit.run_id for unit in known if not unit.agents_rate_recorded]
    checked = [unit for unit in known if unit.agents_rate_recorded]
    newest = any(_prices_preflight(unit.version) for unit in checked)
    priced = [unit for unit in checked if _prices_preflight(unit.version) == newest]
    older = [unit.run_id for unit in checked if _prices_preflight(unit.version) != newest]
    return priced, older, unchecked


@dataclass(frozen=True)
class Summary:
    """One benchmark row, the n behind every figure, and the runs it was built from."""

    label: str
    date: str
    concurrency: int
    kind: str
    fake: bool
    setup: dict[str, Any]
    reports: int
    latency_n: int
    latency_p50_s: float | None
    latency_p95_s: float | None
    throughput_per_min: float | None
    cost_n: int
    cost_p50_usd: float | None
    tokens_n: int
    tokens_p50: float | None
    no_machine_s: list[str]
    unknown_cost: list[str]
    older_cost_rule: list[str]
    agents_rate_not_recorded: list[str]
    left_out: dict[str, int]
    unreadable: list[str]
    runs: list[dict[str, Any]]


def summarize(
    batch: Batch,
    label: str,
    concurrency: int,
    date: str,
    include_fake: bool = False,
    training: bool = False,
) -> Summary:
    """Build one benchmark row from one batch.

    Raises:
        ValueError: If concurrency is below 1, no run counts, the runs are not one
            setup (including model-backed runs from before and after cost report
            version 8), no counted run has machine_s, machine_s comes from cost
            report version 4 beside a later one, or from a version with no rule.
    """
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError(f"concurrency must be a whole number of at least 1, got {concurrency!r}")
    kind = "trained" if training else "imported"
    chosen, left_out = _select(batch.units, include_fake, kind)
    if not chosen:
        raise ValueError(f"no run counts as a report of this kind (left out: {dict(left_out)})")
    _one_agents_rate_rule(chosen)
    setup = _one_setup(chosen)
    timed = [unit.machine_s for unit in chosen if unit.machine_s is not None]
    if not timed:
        raise ValueError(
            "no counted run has machine_s; latency needs cost report version 4 or later"
        )
    timed_units = [unit for unit in chosen if unit.machine_s is not None]
    no_rule = sorted({unit.version for unit in timed_units if unit.version not in MACHINE_S_RULE})
    if no_rule:
        raise ValueError(f"machine_s from cost report versions {no_rule}, which have no rule")
    rules = {MACHINE_S_RULE[unit.version] for unit in timed_units}
    measured_by = sorted({unit.version for unit in timed_units})
    if len(rules) > 1:
        raise ValueError(
            f"machine_s was measured two ways (cost report versions {measured_by}); "
            "version 4 cannot be pooled with a later one"
        )
    priced, older, unchecked = _one_cost_rule(chosen)
    sequential = concurrency == 1
    costs = [unit.usd for unit in priced] if sequential else []
    tokens = [float(unit.tokens) for unit in priced if unit.tokens is not None]
    return Summary(
        label=label,
        date=date,
        concurrency=concurrency,
        kind=kind,
        fake=include_fake,
        setup=setup,
        reports=len(chosen),
        latency_n=len(timed),
        latency_p50_s=_percentile(timed, 50),
        latency_p95_s=_percentile(timed, 95),
        throughput_per_min=60 * len(timed) / sum(timed) if sequential and sum(timed) else None,
        cost_n=len(costs),
        cost_p50_usd=_percentile(costs, 50),
        tokens_n=len(tokens),
        tokens_p50=_percentile(tokens, 50),
        no_machine_s=[unit.run_id for unit in chosen if unit.machine_s is None],
        unknown_cost=[unit.run_id for unit in chosen if unit.usd is None],
        older_cost_rule=older,
        agents_rate_not_recorded=unchecked,
        left_out=dict(left_out),
        unreadable=list(batch.unreadable),
        runs=[asdict(unit) for unit in chosen],
    )


def _figure(
    value: float | None,
    digits: int,
) -> str:
    return "unknown" if value is None else f"{value:.{digits}f}"


def table_row(
    summary: Summary,
) -> str:
    """The row for benchmarks/README.md's "What to record" table: 7 cells, n beside each."""
    n = summary.latency_n
    tokens = f"{_figure(summary.tokens_p50, 0)} tokens median (n={summary.tokens_n})"
    if summary.concurrency == 1:
        throughput = f"{_figure(summary.throughput_per_min, 2)} reports/min (n={n})"
        dollars = f"${_figure(summary.cost_p50_usd, 4)} median (n={summary.cost_n}), lower bound"
    else:
        throughput = "not computed above concurrency 1"
        dollars = "dollars not computed above concurrency 1"
    label = summary.label + (" (FAKE: times Python, not a model)" if summary.fake else "")
    cells = [
        label,
        str(summary.concurrency),
        f"{_figure(summary.latency_p50_s, 2)} s (n={n})",
        f"{_figure(summary.latency_p95_s, 2)} s (n={n})",
        throughput,
        f"{dollars}; {tokens}",
        summary.date,
    ]
    return "| " + " | ".join(cells) + " |"


def notes(
    summary: Summary,
) -> list[str]:
    """Plain lines a reader needs before quoting the row."""
    setup = ", ".join(f"{name} {value}" for name, value in summary.setup.items())
    lines = [f"{summary.reports} {summary.kind} reports, one setup: {setup}"]
    lines += [f"left out, {reason}: {count}" for reason, count in sorted(summary.left_out.items())]
    if summary.no_machine_s:
        lines.append(
            "left out of the time figures (no machine_s, cost report before version 4): "
            f"{len(summary.no_machine_s)} of {summary.reports}: {', '.join(summary.no_machine_s)}"
        )
    if summary.unknown_cost:
        lines.append(
            "unknown spend (a priced state reported none: often no GPU rate set, or from "
            "version 7 a preflight server error), left out of "
            f"dollars and tokens: {len(summary.unknown_cost)} of {summary.reports}: "
            f"{', '.join(summary.unknown_cost)}"
        )
    if summary.older_cost_rule:
        lines.append(
            "dollars and tokens counted without preflight (cost report before version 7), "
            f"left out of dollars and tokens: {len(summary.older_cost_rule)} of "
            f"{summary.reports}: {', '.join(summary.older_cost_rule)}"
        )
    if summary.agents_rate_not_recorded:
        lines.append(
            "model-backed auditor with no saved agents' GPU rate (cost report before "
            "version 8, or the rate was not set), left out of dollars and tokens: "
            f"{len(summary.agents_rate_not_recorded)} of {summary.reports}: "
            f"{', '.join(summary.agents_rate_not_recorded)}"
        )
    lines.append("GPU dollars leave out model loading and idle time, so they are a lower bound")
    if summary.concurrency > 1:
        lines.append("throughput and dollars need wall-clock timing of overlapping runs")
    lines += [f"unreadable, left out: {line}" for line in summary.unreadable]
    if summary.fake:
        lines.append("FAKE runs only: these numbers time the scripted stand-ins, not a model")
    return lines


def save_summary(
    path: Path,
    summary: Summary,
) -> None:
    """Write the summary as JSON to a new file. Mode "x" refuses one that exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, indent=2, default=str)


def _parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize one batch of runs for benchmarks/")
    parser.add_argument(
        "--runs-dir", type=Path, required=True, help="This batch's --db folder, one batch only"
    )
    parser.add_argument("--label", required=True, help="Model, precision, runtime, instance")
    parser.add_argument("--concurrency", type=int, default=1, help="Runs at once (stated)")
    parser.add_argument("--date", default=datetime.now(UTC).date().isoformat())
    parser.add_argument("--training", action="store_true", help="Summarize runs that trained")
    parser.add_argument("--include-fake", action="store_true", help="Summarize fake runs only")
    parser.add_argument("--out", type=Path, help="Also save the summary as JSON (a new file)")
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
) -> None:
    """Read the batch, print the row and its notes, and optionally save the summary."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args(argv)
    try:
        batch = load_batch(args.runs_dir)
        summary = summarize(
            batch, args.label, args.concurrency, args.date, args.include_fake, args.training
        )
        if args.out is not None:
            save_summary(args.out, summary)
    except FileExistsError:
        raise SystemExit(f"{args.out} exists; results are never overwritten") from None
    except ValueError as exc:
        raise SystemExit(f"no benchmark: {exc}") from None
    print(table_row(summary))
    for line in notes(summary):
        print(f"- {line}")


if __name__ == "__main__":
    main()
