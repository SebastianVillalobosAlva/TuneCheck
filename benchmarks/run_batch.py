"""Run one benchmark batch: the same request N times, one at a time, then summarize it.

The course's benchmarks deliverable needs p50 and p95 latency and cost per
comparison report from real runs (benchmarks/README.md). This runs the batch the
README describes into a new folder and prints the README row, so on the GPU VM a
batch is one command:

    uv run python -m benchmarks.run_batch --served-run run.json --count 5 \\
        --task "audit the support adapter" --runs-dir runs/bench-2026-12-02 \\
        --max-batch-usd 5 --label "Qwen3-8B bf16, vllm-0.32.0, g3.large" \\
        --out benchmarks/results/2026-12-02.json

The rules, so the row means what it says:

- One batch, one folder. --runs-dir must not exist yet; its database is
  runs-dir/tunecheck.db, and every run's cost_and_latency.json goes beside it.
  Runs are built by tunecheck.main.build_handlers, as the CLI builds them.
- One run at a time (concurrency 1), so throughput and dollars can be computed.
- Caps: --max-iterations and --max-budget-usd per run, and --max-batch-usd for
  the batch. The batch stops before the next run once the known spend so far
  reaches it. Unknown spend (no GPU rate in the run file) is counted apart and
  printed: the cap cannot bound what is not priced.
- The batch stops at the first run that does not reach REPORT_READY or DONE, or
  that raises, with the reason. Failed runs stay in the folder, and the summary
  counts them as left out. A run waiting for a person at AWAITING_APPROVAL or
  NEEDS_REVIEW also stops it: no approval is typed for anyone. On main a served
  run always waits to have its draft suite approved; a frozen suite (#123) lets
  it go on.
- A run reaching REPORT_READY is left there, undecided: the report exists, and
  the time waiting for a decision is not machine time.
- A batch that stopped early prints its row marked STOPPED and saves no --out
  file, so only a finished batch becomes a results file.
- --fake-run runs the scripted stand-ins with the fake approver (no person), to
  try the runner; the row is marked FAKE, and --out may not point into
  benchmarks/results.
"""

import argparse
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.summarize import Summary, load_batch, notes, save_summary, summarize, table_row
from tunecheck.main import build_handlers
from tunecheck.platform.database import RunDatabase
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.graph import MAX_BUDGET_USD, MAX_STEPS, run_request
from tunecheck.platform.integration import FAKE_CONFIG
from tunecheck.platform.orchestrator import MAX_TRAINING_RETRIES
from tunecheck.platform.served_run import load_served_run
from tunecheck.platform.states import State

logger = logging.getLogger(__name__)

DB_NAME = "tunecheck.db"
# A run that got this far made its report; anything else stops the batch.
REPORTED = (State.REPORT_READY, State.DONE)
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class BatchLimits:
    """The caps on one batch, passed as arguments (AGENTS.md: cap the loop)."""

    count: int
    max_batch_usd: float
    max_steps: int = MAX_STEPS
    max_budget_usd: float = MAX_BUDGET_USD
    max_training_retries: int = MAX_TRAINING_RETRIES


@dataclass
class BatchResult:
    """What one batch did: its runs, the spend known so far, and why it stopped early."""

    runs_dir: Path
    planned: int
    runs: list[tuple[str, State]] = field(default_factory=list)
    known_usd: float = 0.0
    unknown_spend_runs: list[str] = field(default_factory=list)
    stopped: str | None = None


def _check_limits(
    limits: BatchLimits,
) -> None:
    if type(limits.count) is not int or limits.count < 1:
        raise ValueError(f"count must be a whole number of at least 1, got {limits.count!r}")
    usd = limits.max_batch_usd
    if isinstance(usd, bool) or not isinstance(usd, int | float) or not 0 < usd < float("inf"):
        raise ValueError(f"max_batch_usd must be a finite number above 0, got {usd!r}")


def _trained(
    served_run: Path | None,
) -> bool:
    """Whether the batch's candidate is trained in each run, for the summary."""
    config = FAKE_CONFIG if served_run is None else load_served_run(served_run)[0]
    return config.candidate.source == "train"


def _add_spend(
    result: BatchResult,
    db: RunDatabase,
    run_id: str,
) -> None:
    measured = db.measurements(run_id)
    result.known_usd += measured.total_usd
    if measured.unreported_usage:
        result.unknown_spend_runs.append(run_id)


def run_batch(
    task: str,
    limits: BatchLimits,
    runs_dir: Path,
    served_run: Path | None = None,
) -> tuple[BatchResult, bool]:
    """Run the request limits.count times, one after another, into a new folder.

    Args:
        task: The developer's request, the same for every run.
        limits: How many runs, and the caps per run and for the batch.
        runs_dir: A new folder for this batch alone.
        served_run: The served run file, or None for the fakes (with the fake
            approver).

    Returns:
        The runs, the spend, and why the batch stopped early, if it did; and
        whether the candidate is trained, for the summary. A run that raises
        stops the batch with the error as the reason, not as an exception.

    Raises:
        ValueError, OSError: If a limit is out of range or the run file cannot
            be used. Nothing has run then.
        FileExistsError: If runs_dir exists, so two batches never mix.
    """
    _check_limits(limits)
    if runs_dir.exists():
        raise FileExistsError(f"{runs_dir} exists; every batch needs a new folder")
    handlers = build_handlers(served_run, served_run is None, runs_dir, limits.max_training_retries)
    trained = _trained(served_run)  # Both before the folder: a bad file stops here.
    runs_dir.mkdir(parents=True)
    db = RunDatabase(runs_dir / DB_NAME)
    runner = run_request if served_run is not None else run_with_fake_approvals
    result = BatchResult(runs_dir=runs_dir, planned=limits.count)
    for number in range(1, limits.count + 1):
        if result.known_usd >= limits.max_batch_usd:
            result.stopped = (
                f"known spend ${result.known_usd:.4f} reached max_batch_usd "
                f"({limits.max_batch_usd:g}) before run {number}"
            )
            break
        try:
            end = runner(
                task,
                db,
                handlers,
                max_steps=limits.max_steps,
                max_budget_usd=limits.max_budget_usd,
                runs_dir=runs_dir,
            )
        except Exception as exc:  # A crash stops the batch with its reason, like a FAILED run.
            logger.exception(f"run {number} raised")
            result.stopped = f"run {number} raised {type(exc).__name__}: {exc}"
            break
        result.runs.append((end.run_id, end.to_state))
        _add_spend(result, db, end.run_id)
        logger.info(f"run {number}/{limits.count} {end.run_id}: {end.to_state}")
        if end.to_state not in REPORTED:
            result.stopped = f"run {number} ({end.run_id}) stopped at {end.to_state}: {end.reason}"
            break
    return result, trained


def _print_summary(
    result: BatchResult,
    summary: Summary,
) -> None:
    """The README row and its notes, marked STOPPED for a batch that stopped early."""
    row = table_row(summary)
    if result.stopped:
        row = f"STOPPED after {len(result.runs)} of {result.planned} runs (not a result): {row}"
    print(row)
    for line in notes(summary):
        print(f"- {line}")
    print(f"- known spend ${result.known_usd:.4f} over {len(result.runs)} runs")
    if result.unknown_spend_runs:
        print(
            f"- unknown spend (not priced, not capped): {len(result.unknown_spend_runs)} of "
            f"{len(result.runs)}: {', '.join(result.unknown_spend_runs)}"
        )


def _parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one benchmark batch, then summarize it")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--served-run", type=Path, help="The served run file (real runs)")
    mode.add_argument("--fake-run", action="store_true", help="Try the runner on the fakes")
    parser.add_argument("--task", required=True, help="The request, the same for every run")
    parser.add_argument("--count", type=int, required=True, help="How many runs")
    parser.add_argument("--runs-dir", type=Path, required=True, help="A new folder")
    parser.add_argument("--label", required=True, help="Model, precision, runtime, instance")
    parser.add_argument("--max-batch-usd", type=float, required=True, help="Known-spend cap")
    parser.add_argument("--out", type=Path, help="Save the summary as JSON (finished batch only)")
    parser.add_argument("--max-iterations", type=int, default=MAX_STEPS)
    parser.add_argument("--max-budget-usd", type=float, default=MAX_BUDGET_USD)
    parser.add_argument("--max-training-retries", type=int, default=MAX_TRAINING_RETRIES)
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        parser.error(f"{args.out} exists; results are never overwritten")
    if args.fake_run and args.out is not None and args.out.resolve().is_relative_to(RESULTS_DIR):
        parser.error("a fake batch is not a result; do not save it in benchmarks/results")
    return args


def _save(
    out: Path,
    summary: Summary,
) -> None:
    try:
        save_summary(out, summary)
    except OSError as exc:  # The row is already printed; the runs stay in the folder.
        raise SystemExit(f"summary not saved to {out}: {exc}") from None
    print(f"saved {out}")


def main(
    argv: list[str] | None = None,
) -> None:
    """Run the batch, print the README row and its notes, then save a finished batch."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args(argv)
    limits = BatchLimits(
        args.count,
        args.max_batch_usd,
        args.max_iterations,
        args.max_budget_usd,
        args.max_training_retries,
    )
    try:
        result, trained = run_batch(args.task, limits, args.runs_dir, args.served_run)
    except (OSError, ValueError) as exc:  # Setup only: runs raising are caught per run.
        raise SystemExit(f"batch not started: {exc}") from None
    if result.stopped:
        print(f"STOPPED after {len(result.runs)} of {result.planned} runs: {result.stopped}")
    date = datetime.now(UTC).date().isoformat()
    try:
        summary = summarize(
            load_batch(result.runs_dir), args.label, 1, date, args.fake_run, trained
        )
    except ValueError as exc:
        raise SystemExit(f"no benchmark from {args.runs_dir}: {exc}") from None
    _print_summary(result, summary)
    if result.stopped:
        raise SystemExit("batch stopped early: no results file saved")
    if args.out is not None:
        _save(args.out, summary)


if __name__ == "__main__":
    main()
