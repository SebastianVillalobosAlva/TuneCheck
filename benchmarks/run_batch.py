"""Run one benchmark batch: the same request N times, one at a time, then summarize it.

The course's benchmarks deliverable needs p50 and p95 latency and cost per
comparison report from real runs (benchmarks/README.md). This runs the batch the
README describes into a new folder and prints the README row, so on the GPU VM a
batch is one command:

    uv run python -m benchmarks.run_batch --served-run run.json --count 5 \\
        --task "audit the support adapter" --runs-dir runs/bench-2026-12-02 \\
        --label "Qwen3-8B bf16, vllm-0.32.0, g3.large" --out benchmarks/results/2026-12-02.json

The rules, so the row means what it says:

- One batch, one folder. --runs-dir must not exist yet; its database is
  runs-dir/tunecheck.db, and every run's cost_and_latency.json goes beside it.
- One run at a time (concurrency 1), so throughput and dollars can be computed.
- A run that stops anywhere but REPORT_READY or DONE stops the batch, with the
  reason. Failed runs stay in the folder, and the summary counts them as left
  out. A run waiting for a person at AWAITING_APPROVAL or NEEDS_REVIEW also stops
  the batch: no approval is typed for anyone. On main a served run always waits
  to have its draft suite approved; a frozen suite (#123) lets it go on.
- A run reaching REPORT_READY is not decided: the report exists, and the time
  waiting for a decision is not machine time.
- --fake-run runs the scripted stand-ins with the fake approver (no person), to
  try the runner; the summary is then marked FAKE and is never a result.
"""

import argparse
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.summarize import Summary, load_batch, notes, save_summary, summarize, table_row
from tunecheck.platform.database import RunDatabase
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.graph import MAX_BUDGET_USD, MAX_STEPS, run_request
from tunecheck.platform.handlers import Handler
from tunecheck.platform.integration import FAKE_CONFIG, fake_run_handlers
from tunecheck.platform.orchestrator import MAX_TRAINING_RETRIES, training_failed_handler
from tunecheck.platform.served_run import (
    load_agents_target,
    load_served_run,
    served_run_handlers,
)
from tunecheck.platform.states import State

logger = logging.getLogger(__name__)

DB_NAME = "tunecheck.db"
# A run that got this far made its report; anything else stops the batch.
REPORTED = (State.REPORT_READY, State.DONE)


@dataclass
class BatchResult:
    """What one batch did: the runs it started, and why it stopped early, if it did."""

    runs_dir: Path
    planned: int
    runs: list[tuple[str, State]] = field(default_factory=list)
    stopped: str | None = None


def _handlers(
    served_run: Path | None,
    runs_dir: Path,
) -> tuple[dict[State, Handler], bool]:
    """The handlers for every run in the batch, and whether the candidate is trained."""
    if served_run is None:
        handlers = fake_run_handlers(runs_dir)
        trained = FAKE_CONFIG.candidate.source == "train"
    else:
        config, target = load_served_run(served_run)
        agents = load_agents_target(served_run)
        handlers = served_run_handlers(config, target, runs_dir, agents=agents)
        trained = config.candidate.source == "train"
    handlers[State.TRAINING_FAILED] = training_failed_handler(MAX_TRAINING_RETRIES)
    return handlers, trained


def run_batch(
    task: str,
    count: int,
    runs_dir: Path,
    served_run: Path | None = None,
    max_steps: int = MAX_STEPS,
    max_budget_usd: float = MAX_BUDGET_USD,
) -> tuple[BatchResult, bool]:
    """Run the request count times, one after another, into a new folder.

    Args:
        task: The developer's request, the same for every run.
        count: How many runs, at least 1.
        runs_dir: A new folder for this batch alone.
        served_run: The served run file, or None for the fakes (with the fake
            approver).
        max_steps: Step ceiling per run.
        max_budget_usd: Budget ceiling per run.

    Returns:
        The runs and why the batch stopped early, if it did; and whether the
        candidate is trained, for the summary.

    Raises:
        ValueError: If count is below 1, or the run file cannot be used.
        FileExistsError: If runs_dir exists, so two batches never mix.
    """
    if type(count) is not int or count < 1:
        raise ValueError(f"count must be a whole number of at least 1, got {count!r}")
    if runs_dir.exists():
        raise FileExistsError(f"{runs_dir} exists; every batch needs a new folder")
    handlers, trained = _handlers(served_run, runs_dir)  # Before the folder: a bad file stops.
    runs_dir.mkdir(parents=True)
    db = RunDatabase(runs_dir / DB_NAME)
    runner = run_request if served_run is not None else run_with_fake_approvals
    result = BatchResult(runs_dir=runs_dir, planned=count)
    for number in range(1, count + 1):
        end = runner(
            task,
            db,
            handlers,
            max_steps=max_steps,
            max_budget_usd=max_budget_usd,
            runs_dir=runs_dir,
        )
        result.runs.append((end.run_id, end.to_state))
        logger.info(f"run {number}/{count} {end.run_id}: {end.to_state}")
        if end.to_state not in REPORTED:
            result.stopped = f"run {number} ({end.run_id}) stopped at {end.to_state}: {end.reason}"
            break
    return result, trained


def _summary(
    result: BatchResult,
    label: str,
    fake: bool,
    trained: bool,
    out: Path | None,
) -> Summary:
    """Summarize the batch folder (concurrency 1) and save it to out if given."""
    date = datetime.now(UTC).date().isoformat()
    summary = summarize(load_batch(result.runs_dir), label, 1, date, fake, trained)
    if out is not None:
        save_summary(out, summary)
    return summary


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
    parser.add_argument("--out", type=Path, help="Also save the summary as JSON (a new file)")
    parser.add_argument("--max-iterations", type=int, default=MAX_STEPS)
    parser.add_argument("--max-budget-usd", type=float, default=MAX_BUDGET_USD)
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
) -> None:
    """Run the batch, then print the README row and its notes."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args(argv)
    if args.out is not None and args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    try:
        result, trained = run_batch(
            args.task,
            args.count,
            args.runs_dir,
            args.served_run,
            args.max_iterations,
            args.max_budget_usd,
        )
    except (OSError, ValueError) as exc:  # FileExistsError is an OSError.
        raise SystemExit(f"batch not started: {exc}") from None
    if result.stopped:
        print(f"STOPPED after {len(result.runs)} of {result.planned} runs: {result.stopped}")
    try:
        summary = _summary(result, args.label, args.fake_run, trained, args.out)
    except ValueError as exc:
        raise SystemExit(f"no benchmark from {args.runs_dir}: {exc}") from None
    print(table_row(summary))
    for line in notes(summary):
        print(f"- {line}")
    if result.stopped:
        raise SystemExit(f"batch stopped early after {len(result.runs)} runs")


if __name__ == "__main__":
    main()
