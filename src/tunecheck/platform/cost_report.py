"""Cost and latency for one run, saved beside its report (plan section 9).

The unit of work is one comparison report. build_cost_report reads everything
from the run database, which is the source of truth, and write_cost_report saves
it as cost_and_latency.json in the run's folder.

Fields of the record (all JSON-safe; seconds and dollars are plain floats,
tokens are ints):

- cost_report_version, run_id, unit_of_work
- ended_in, end_reason: the terminal state and why, or None while the run goes on
- report_path: the report INVESTIGATE saved. None means the run made no report
- requested_model, final_model, base_revision, config_revision, suite_ref,
  state_machine_version: the versions the numbers belong to (hard rule 8). A
  value is None when the run never saved it
- candidate_source, includes_training, comparability: a report that imports an
  adapter is never compared with one that includes training
- end_to_end_s: the whole run, training included
- comparison: every state except TRAINING
- training: TRAINING only, kept apart, with training_attempts, training_retries
  and model_switches
- by_state: each state that had a handler run, with its handler_runs
- failed_cases_and_retries: model_error_episodes per arm (None if AUDIT_RUN did
  not save them), training_retries, and handler_runs
- unreported_usage, spend_is_complete: states whose handler reported no usage.
  Their spend is unknown, not zero, so the totals are then a lower bound
- setup_and_model_loading_s: None. Not measured until real model serving is
  wired in. None means "not measured", never 0
"""

import json
import logging
from pathlib import Path
from typing import Any

from tunecheck.contracts import RunConfig
from tunecheck.platform.database import (
    CONFIG_KEY,
    RunDatabase,
    RunMeasurements,
    SpendTotals,
)
from tunecheck.platform.states import STATE_MACHINE_VERSION, State

logger = logging.getLogger(__name__)

COST_REPORT_VERSION: int = 1
COST_REPORT_FILE: str = "cost_and_latency.json"

_SETUP_NOTE = (
    "Not measured yet: no real model serving is wired in. Training's serving will report it later."
)
_COMPARABILITY = {
    "train": "Includes training. Compare only with other runs that include training.",
    "existing_adapter": (
        "Imports an existing adapter, so no training cost. "
        "Never compare with a run that includes training."
    ),
}
_COMPARABILITY_UNKNOWN = "The run saved no config, so its candidate source is unknown."


def _spend(
    totals: SpendTotals,
) -> dict[str, Any]:
    """The cost fields for a group of handler runs."""
    return {
        "elapsed_s": totals.elapsed_s,
        "hosted_api_usd": totals.hosted_api_usd,
        "gpu_usd": totals.gpu_usd,
        "total_usd": totals.total_usd,
        "input_tokens": totals.input_tokens,
        "output_tokens": totals.output_tokens,
    }


def _last_outputs(
    db: RunDatabase,
    run_id: str,
    state: State,
) -> dict[str, Any]:
    """The outputs of the latest move out of a state, or {} if it never moved."""
    found: dict[str, Any] = {}
    for move in db.transitions(run_id):
        if move.from_state is state:
            found = move.outputs
    return found


def _latest_config(
    db: RunDatabase,
    run_id: str,
) -> RunConfig | None:
    """The latest config the run saved, or None."""
    config = None
    for move in db.transitions(run_id):
        if CONFIG_KEY in move.outputs:
            config = RunConfig.model_validate(move.outputs[CONFIG_KEY])
    return config


def _suite_ref(
    db: RunDatabase,
    run_id: str,
) -> str | None:
    """The suite the comparison used, if a state saved it."""
    for state in (State.AUDIT_RUN, State.SUITE_FROZEN):
        ref = _last_outputs(db, run_id, state).get("suite_ref")
        if ref is not None:
            return ref
    return None


def _versions(
    db: RunDatabase,
    run_id: str,
    measured: RunMeasurements,
) -> dict[str, Any]:
    """The versions the numbers belong to."""
    config = _latest_config(db, run_id)
    return {
        "requested_model": measured.requested_model,
        "final_model": measured.final_model,
        "base_revision": None if config is None else config.base_revision,
        "config_revision": None if config is None else config.revision(),
        "suite_ref": _suite_ref(db, run_id),
        "state_machine_version": STATE_MACHINE_VERSION,
    }


def _by_state(
    measured: RunMeasurements,
) -> dict[str, Any]:
    """Each state's spend and handler runs, in a stable order."""
    return {
        str(state): {**_spend(spend.totals), "handler_runs": spend.handler_runs}
        for state, spend in sorted(measured.by_state.items())
    }


def build_cost_report(
    db: RunDatabase,
    run_id: str,
) -> dict[str, Any]:
    """Build the cost and latency record for one run, from the run database.

    Args:
        db: The run database.
        run_id: The run to report on. It may still be running.

    Returns:
        A JSON-safe dict; the module docstring lists its fields.

    Raises:
        RunNotFoundError: If the run does not exist.
    """
    measured = db.measurements(run_id)
    ended = db.terminal_state(run_id)
    report_path = _last_outputs(db, run_id, State.INVESTIGATE).get("report_path")
    errors = _last_outputs(db, run_id, State.AUDIT_RUN).get("model_error_episodes")
    trained = measured.candidate_source == "train"
    return {
        "cost_report_version": COST_REPORT_VERSION,
        "run_id": run_id,
        "unit_of_work": "one comparison report",
        "ended_in": None if ended is None else str(ended.to_state),
        "end_reason": None if ended is None else ended.reason,
        "report_path": report_path,
        **_versions(db, run_id, measured),
        "candidate_source": measured.candidate_source,
        "includes_training": trained,
        "comparability": _COMPARABILITY.get(measured.candidate_source, _COMPARABILITY_UNKNOWN),
        "end_to_end_s": measured.end_to_end_s,
        "comparison": _spend(measured.comparison),
        "training": {
            **_spend(measured.training),
            "training_attempts": measured.training_attempts,
            "training_retries": measured.training_retries,
            "model_switches": measured.model_switches,
        },
        "by_state": _by_state(measured),
        "failed_cases_and_retries": {
            "model_error_episodes": errors,
            "training_retries": measured.training_retries,
            "handler_runs": measured.handler_runs,
        },
        "unreported_usage": [str(state) for state in measured.unreported_usage],
        "spend_is_complete": not measured.unreported_usage,
        "setup_and_model_loading_s": None,
        "setup_and_model_loading_note": _SETUP_NOTE,
    }


def write_cost_report(
    db: RunDatabase,
    run_id: str,
    run_dir: Path,
) -> Path:
    """Save the run's cost and latency record as JSON in run_dir.

    The numbers are derived from the database, which is the source of truth, so
    an older file for the same run is overwritten.

    Args:
        db: The run database.
        run_id: The run to report on.
        run_dir: The folder to write into. Created if missing.

    Returns:
        The path of the file written.

    Raises:
        RunNotFoundError: If the run does not exist.
        OSError: If the file cannot be written.
    """
    report = build_cost_report(db, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / COST_REPORT_FILE
    # allow_nan=False: a NaN would be invalid JSON, so it must fail loudly.
    path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def _spend_line(
    label: str,
    spend: dict[str, Any],
) -> str:
    """One terminal line for a group of spend fields."""
    return (
        f"{label}: {spend['elapsed_s']:.3f} s, hosted ${spend['hosted_api_usd']:.4f}, "
        f"gpu ${spend['gpu_usd']:.4f}, total ${spend['total_usd']:.4f}, "
        f"tokens in {spend['input_tokens']} out {spend['output_tokens']}"
    )


def format_cost_report(
    report: dict[str, Any],
) -> str:
    """A short plain-text view of a cost report, for the terminal.

    Args:
        report: What build_cost_report returned.

    Returns:
        Several lines. Training is on its own line. A run with incomplete spend or
        without a report says so.
    """
    training = report["training"]
    ended = report["ended_in"] or "still running"
    reason = report["end_reason"] or "no reason yet"
    lines = [
        f"run {report['run_id']} ({report['unit_of_work']})",
        f"ended in: {ended} ({reason})",
        f"models: requested {report['requested_model']}, final {report['final_model']}",
        f"end to end: {report['end_to_end_s']:.3f} s",
        _spend_line("comparison", report["comparison"]),
        _spend_line("training (separate)", training),
        f"training attempts {training['training_attempts']}, retries "
        f"{training['training_retries']}, model switches {training['model_switches']}",
        f"comparability: {report['comparability']}",
        "setup and model loading: not measured",
    ]
    if not report["spend_is_complete"]:
        states = ", ".join(report["unreported_usage"])
        lines.append(f"SPEND INCOMPLETE: no usage reported by {states}; totals are a lower bound")
    if report["report_path"] is None:
        lines.append("NO REPORT: this run did not produce a comparison report")
    return "\n".join(lines)
