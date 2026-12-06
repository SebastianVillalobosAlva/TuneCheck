"""Cost and latency for one run, saved beside its report (plan section 9).

The unit of work is one comparison report. build_cost_report reads everything
from the run database, which is the source of truth, and write_cost_report saves
it as cost_and_latency.json in the run's folder.

Version 2 changed the record: includes_training says what ran, not what was
configured; state_machine_version is the run's own; every bucket reports its
unreported handler runs; suite_frozen is new; handler_runs moved to the top level.

Version 3 changed the record: when every handler run in a bucket reported no
usage, its dollars and tokens are None, not 0.

Version 4 changed the record (issue #134): person_wait_s and machine_s are new,
and machine_s is now the latency number, because end_to_end_s also counts the
hours a run can sit waiting for a person to approve. spend_meaning says what each
dollar field covers in the code as it is now, and the setup note points to
where model loading is measured.

Version 5 changed person_wait_s (#151 review, #166): a wait at a person's step
ends where the first person's-step handler in it starts (saved as started_at),
not at the move out of it, so the handler's own work (reading the decision) is
machine time. The fields are unchanged; benchmarks refuse to pool 4 with 5.

Version 6 added agent_calls (promised in #152): every call to an agent's model,
by state, with how many failed or went unpriced, their seconds, tokens, models
and instances; an unpriced call makes spend_is_complete false.
spend_meaning now says gpu_usd also counts the agents' GPU time at INVESTIGATE.
It also added auditor: which auditor INVESTIGATE was set up with, model and caps,
so benchmarks never pool a fake-auditor run with a model-backed one (#171 review).
machine_s is measured as in 5, so benchmarks pool 5 and 6.

Version 7 counts PREFLIGHT's spend: its episodes' tokens, and their seconds at
serving.gpu_usd_per_hour, as AUDIT_RUN counts both arms' (#178 review). Before,
PREFLIGHT reported none, so every served run listed it in unreported_usage and
its dollars were in no figure. The fields are unchanged, but comparison dollars
now include preflight, so benchmarks do not pool 7's dollars with 6's or older.
machine_s is measured as in 5.

Version 8 adds the agents' instance and hourly GPU rate to auditor (#193), since
INVESTIGATE's agent seconds are priced at that rate: benchmarks refuse to pool runs
whose agents ran elsewhere or at another rate. Spend and machine_s are counted as in 7.

Version 9 adds eval_builder: who drafted the suite at EVAL_DRAFT (the
hand-written draft, or the eval builder agent on the agents' model with its
target and caps). With the builder, EVAL_DRAFT reports its calls' tokens and
seconds at agents.gpu_usd_per_hour, so comparison dollars can include drafting;
spend_meaning says so, and benchmarks never pool runs whose drafting differs.

Not for blinded readers. The record says whether the candidate was trained or
imported, and how training went (attempts, retries, model switches, seconds).
Keep it with the run folder and the key holder (evals/DESIGN.md); do not show
it to anyone who scores or labels a run blind.

Fields of the record (all JSON-safe; seconds and dollars are plain floats,
tokens are ints):

- cost_report_version, run_id, unit_of_work
- ended_in, end_reason: the terminal state and why, or None while the run goes on
- report_path: the report INVESTIGATE saved. None means the run made no report
- requested_model, final_model, base_revision, config_revision, suite_ref,
  suite_frozen, state_machine_version: the versions the numbers belong to (hard
  rule 8). A value is None when the run never saved it. state_machine_version is
  the one stored on the run, not the current code's. suite_frozen is False for a
  draft suite
- candidate_source: what the config asked for (train or existing_adapter)
- includes_training: True only if a TRAINING handler actually ran. A run that
  was configured to train but was stopped before TRAINING is False
- comparability: plain words on what the run can be compared with
- end_to_end_s: the whole run, training included, from the first move to the
  later of the last move and the last handler run saved. It includes time spent
  waiting for a person, so it is not the latency number
- person_wait_s: the part of end_to_end_s when every branch waited for a person
  and the platform had no work (database.person_wait_s)
- machine_s: end_to_end_s minus person_wait_s. The latency number
- spend_meaning: plain words on what hosted_api_usd and gpu_usd cover
- handler_runs: how many handler runs the run made
- comparison: every state except TRAINING. For a served run it also has
  gpu_cost_basis, "episode_seconds_only": its GPU dollars count episode seconds
  and leave out model loading, serving checks and idle server time, so they
  understate the GPU's cost. Read from AUDIT_RUN, or from PREFLIGHT for a run
  that never reached AUDIT_RUN (version 7). None when the run saved no basis
- training: TRAINING only, kept apart, with training_attempts, training_retries
  and model_switches
- by_state: each state that had a handler run, alphabetical by state name, with
  its handler_runs
- every bucket (comparison, training, each by_state entry) also has
  unreported_handler_runs and spend_is_complete. Unreported spend is unknown,
  not zero, so an incomplete bucket is a lower bound. If no handler run in the
  bucket reported usage, its dollars and tokens are None: nothing is known, so
  there is no lower bound to show. elapsed_s is always a number, because the
  platform times every handler itself
- failed_cases_and_retries: model_error_episodes per arm (None if AUDIT_RUN did
  not save them) and training_retries
- unreported_usage, spend_is_complete: each state whose handler reported no
  usage, once, in the order first seen, and whether the whole run is complete
  (no usage unreported and no agent call unpriced)
- agent_calls: every call the agents made to their model, in every attempt of
  every state (agent_calls table, decision 0009): "total" and "by_state", each
  with calls, failed, unpriced, seconds, input_tokens, output_tokens, models and
  instances. A token sum is None when any call in it has no count, never 0. A
  call is priced when a handler run of its state saved its usage while the call
  was made: its dollars are then in that state's bucket (gpu_usd), or unknown if
  that handler run reported none. A call from an attempt that saved no handler
  run (the process died mid-handler) is unpriced: in no dollar figure. Any
  unpriced call makes spend_is_complete false. INVESTIGATE's own outputs count
  only that attempt's calls (an int), not the run's
- auditor: which auditor the run was configured to use at INVESTIGATE: kind
  ("fake", "agents' model", or None when the run never saved one), model (the
  configured model's name), max_steps and max_tokens, instance and
  gpu_usd_per_hour (the agents instance and the rate its call seconds are priced
  at, from version 8; all None for the fake, which runs no model and has no
  caps; gpu_usd_per_hour is also None for a model-backed run whose agents
  block left the rate unset). It is the setup, not the outcome: a model that stopped early and fell
  back to the fake's findings still has kind "agents' model". Runs whose
  auditor differs did different INVESTIGATE work, so their seconds and dollars
  are not one setup
- eval_builder: who drafted the suite at EVAL_DRAFT (version 9): kind
  ("hand-written", "agents' model", or None when the run saved none: EVAL_DRAFT never
  ran, as with a frozen suite, or a --fake-run), model (the builder's configured
  model), target_cases, max_steps and max_tokens, instance and gpu_usd_per_hour
  (where the builder ran and the rate its call seconds are priced at). All but
  kind are None for the hand-written draft
- setup_and_model_loading_s: None. The model servers start before a run, so a
  run cannot see their loading time; benchmarks/ measures it once per server
  start. None means "not measured in this run", never 0

Each elapsed_s is handler seconds added up. The eval branch and the training
branch run in parallel, so those sums can be larger than end_to_end_s. Quote
machine_s as the latency, not end_to_end_s or the sum of the elapsed_s fields.

by_state adds up to comparison plus training up to floating point rounding: the
same amounts are added in a different order, so the last digit can differ.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from tunecheck.contracts import RunConfig
from tunecheck.platform.database import (
    CONFIG_KEY,
    AgentCall,
    RunDatabase,
    RunMeasurements,
    SpendTotals,
    Transition,
)
from tunecheck.platform.states import BILLED_AS_TRAINING, TERMINAL_STATES, State

logger = logging.getLogger(__name__)

COST_REPORT_VERSION: int = 9
# A served run saves how its GPU dollars were counted under GPU_BASIS_KEY in the
# PREFLIGHT and AUDIT_RUN outputs (_gpu_basis reads them). Episode seconds leave out
# model loading, serving checks and idle server time, so the figure is a lower
# bound, not the GPU's full cost.
GPU_BASIS_KEY: str = "gpu_cost_basis"
GPU_BASIS_EPISODE_SECONDS: str = "episode_seconds_only"
COST_REPORT_FILE: str = "cost_and_latency.json"

_SETUP_NOTE = (
    "Not measured in a run: the model servers start before the run, so it cannot see their "
    "loading time. benchmarks/README.md records it once per server start, cold and warm."
)
# What the dollar fields cover today (issue #134). Saved in every record, so it
# says only what the code does now: change it, and COST_REPORT_VERSION, when a
# handler starts reporting new spend.
SPEND_MEANING: dict[str, str] = {
    "hosted_api_usd": (
        "Hosted model API charges a handler reported. Always 0 today: no handler calls a "
        "hosted API, and agent calls are billed as GPU time on the agents instance (decision "
        "0009), even if an agent were pointed at a hosted model. The coding agent the person "
        "drives (Claude Code or Codex) runs on their own subscription and is not tracked here."
    ),
    "gpu_usd": (
        "GPU time a handler reported, at the instance's hourly rate. PREFLIGHT reports the "
        "summed seconds of its pilot episodes on the base model, and AUDIT_RUN the summed "
        "episode seconds of both audit arms (model requests and the tool calls inside each "
        "episode), each times serving.gpu_usd_per_hour. INVESTIGATE, when the run file has an "
        "agents block, reports the auditor agent's call seconds (agent_calls) times "
        "agents.gpu_usd_per_hour, and EVAL_DRAFT, when that block sets eval_builder_cases, "
        "the eval builder agent's the same way. Model loading, scoring, idle time and "
        "requests a server failure threw away are not included, so it is a lower bound. "
        "With no hourly rate set, "
        "a preflight that lost a case's counts (a server error, or the pilot raising mid-case), "
        "a call "
        "with no token counts (one failed agent call is enough), or a report reused "
        "from an earlier attempt, that state's spend is saved as unknown (unreported_usage), "
        "not as 0; agent calls from an attempt that saved nothing are counted as unpriced in "
        "agent_calls. Training does not report GPU cost yet."
    ),
}
# INVESTIGATE output keys copied into the record's auditor block, under these names.
AUDITOR_FIELDS: dict[str, str] = {
    "kind": "auditor_mode",
    "model": "auditor_configured_model",
    "max_steps": "auditor_max_steps",
    "max_tokens": "auditor_max_tokens",
    "instance": "agents_instance",
    "gpu_usd_per_hour": "agents_gpu_usd_per_hour",
}
# EVAL_DRAFT output keys copied into the record's eval_builder block (version 9).
EVAL_BUILDER_FIELDS: dict[str, str] = {
    "kind": "eval_builder_mode",
    "model": "eval_builder_configured_model",
    "target_cases": "eval_builder_cases",
    "max_steps": "eval_builder_max_steps",
    "max_tokens": "eval_builder_max_tokens",
    "instance": "agents_instance",
    "gpu_usd_per_hour": "agents_gpu_usd_per_hour",
}
_TRAINED = "Includes training. Compare only with other runs that include training."
_IMPORTED = (
    "Imports an existing adapter, so no training cost. "
    "Never compare with a run that includes training."
)
_NOT_STARTED = (
    "Configured to train, but training never started, so this run has no training cost. "
    "Compare it with neither a run that trained nor one that imported an adapter."
)
_TRAINED_NO_CONFIG = (
    "The run saved no config, so its candidate source is unknown, but training ran. "
    "Compare only with other runs that include training."
)
_UNKNOWN = "The run saved no config and no training ran, so its candidate source is unknown."


def _gpu_basis(
    transitions: list[Transition],
) -> Any:
    """How the comparison's GPU dollars were counted: AUDIT_RUN's basis, else PREFLIGHT's.

    A run blocked at preflight still has preflight's GPU dollars, so it keeps the
    lower-bound label too (#198 review).
    """
    for state in (State.AUDIT_RUN, State.PREFLIGHT):
        basis = _last_outputs(transitions, state).get(GPU_BASIS_KEY)
        if basis is not None:
            return basis
    return None


def _comparability(
    measured: RunMeasurements,
) -> str:
    """What this run can be compared with, from what ran and what was configured."""
    source = measured.candidate_source
    if source == "existing_adapter":
        return _IMPORTED
    if measured.training_attempts > 0:
        return _TRAINED if source == "train" else _TRAINED_NO_CONFIG
    return _NOT_STARTED if source == "train" else _UNKNOWN


def _spend(
    totals: SpendTotals,
    handler_runs: int,
    unreported: int,
) -> dict[str, Any]:
    """The cost fields for a group of handler runs, and how many reported no usage.

    Dollars and tokens are None when the group had handler runs and none of them
    reported usage: the spend is unknown, and 0 would read as a real zero.
    """
    unknown = handler_runs > 0 and unreported == handler_runs
    return {
        "elapsed_s": totals.elapsed_s,
        "hosted_api_usd": None if unknown else totals.hosted_api_usd,
        "gpu_usd": None if unknown else totals.gpu_usd,
        "total_usd": None if unknown else totals.total_usd,
        "input_tokens": None if unknown else totals.input_tokens,
        "output_tokens": None if unknown else totals.output_tokens,
        "unreported_handler_runs": unreported,
        "spend_is_complete": unreported == 0,
    }


def _bucket(
    measured: RunMeasurements,
    training: bool,
) -> dict[str, Any]:
    """The cost fields for the training states, or for all the others."""
    totals = measured.training if training else measured.comparison
    states = [
        spend
        for state, spend in measured.by_state.items()
        if (state in BILLED_AS_TRAINING) == training
    ]
    handler_runs = sum(spend.handler_runs for spend in states)
    unreported = sum(spend.unreported_handler_runs for spend in states)
    return _spend(totals, handler_runs, unreported)


def _last_outputs(
    transitions: list[Transition],
    state: State,
) -> dict[str, Any]:
    """The outputs of the latest move out of a state, or {} if it never moved."""
    found: dict[str, Any] = {}
    for move in transitions:
        if move.from_state is state:
            found = move.outputs
    return found


def _latest_config(
    transitions: list[Transition],
) -> RunConfig | None:
    """The latest config the run saved, or None."""
    config = None
    for move in transitions:
        if CONFIG_KEY in move.outputs:
            config = RunConfig.model_validate(move.outputs[CONFIG_KEY])
    return config


def _suite(
    transitions: list[Transition],
) -> tuple[str | None, bool | None]:
    """The suite the comparison used and whether it was frozen, if a state saved them.

    The flag comes from the outputs that name the same suite_ref. None means no
    state saved it, which is not the same as False (a draft suite).
    """
    saved = [_last_outputs(transitions, state) for state in (State.AUDIT_RUN, State.SUITE_FROZEN)]
    refs = [outputs["suite_ref"] for outputs in saved if outputs.get("suite_ref") is not None]
    if not refs:
        return None, None
    for outputs in saved:
        frozen = outputs.get("suite_frozen")
        if outputs.get("suite_ref") == refs[0] and isinstance(frozen, bool):
            return refs[0], frozen
    return refs[0], None


def _auditor(
    outputs: dict[str, Any],
) -> dict[str, Any]:
    """Which auditor wrote the report: model, caps, agents instance and rate; None if unsaved."""
    return {name: outputs.get(key) for name, key in AUDITOR_FIELDS.items()}


def _versions(
    transitions: list[Transition],
    measured: RunMeasurements,
) -> dict[str, Any]:
    """The versions the numbers belong to."""
    config = _latest_config(transitions)
    suite_ref, suite_frozen = _suite(transitions)
    return {
        "requested_model": measured.requested_model,
        "final_model": measured.final_model,
        "base_revision": None if config is None else config.base_revision,
        "config_revision": None if config is None else config.revision(),
        "suite_ref": suite_ref,
        "suite_frozen": suite_frozen,
        "state_machine_version": measured.state_machine_version,
    }


def _by_state(
    measured: RunMeasurements,
) -> dict[str, Any]:
    """Each state's spend and handler runs, alphabetical by state name."""
    return {
        str(state): {
            **_spend(spend.totals, spend.handler_runs, spend.unreported_handler_runs),
            "handler_runs": spend.handler_runs,
        }
        for state, spend in sorted(measured.by_state.items())
    }


def _token_sum(
    counts: list[int | None],
) -> int | None:
    """The sum, or None if any count is unknown: unknown is never added as 0."""
    return None if any(count is None for count in counts) else sum(c or 0 for c in counts)


def _priced(
    call: AgentCall,
    windows: list[tuple[State, datetime, datetime]],
) -> bool:
    """True if a handler run of the call's state, which saved its usage, made the call."""
    made = datetime.fromisoformat(call.created_at)
    return any(state is call.state and start <= made <= end for state, start, end in windows)


def _calls_summary(
    calls: list[AgentCall],
    windows: list[tuple[State, datetime, datetime]],
) -> dict[str, Any]:
    """How many calls, how many failed or unpriced, their seconds, tokens and servers."""
    return {
        "calls": len(calls),
        "failed": sum(call.error is not None for call in calls),
        "unpriced": sum(not _priced(call, windows) for call in calls),
        "seconds": sum((call.seconds for call in calls), 0.0),
        "input_tokens": _token_sum([call.input_tokens for call in calls]),
        "output_tokens": _token_sum([call.output_tokens for call in calls]),
        "models": sorted({call.model for call in calls}),
        "instances": sorted({call.instance for call in calls}),
    }


def _agent_calls(
    calls: list[AgentCall],
    windows: list[tuple[State, datetime, datetime]],
) -> dict[str, Any]:
    """Every agent call of every attempt, in total and by state (alphabetical by state name)."""
    states = sorted({str(call.state) for call in calls})
    return {
        "total": _calls_summary(calls, windows),
        "by_state": {
            state: _calls_summary([call for call in calls if str(call.state) == state], windows)
            for state in states
        },
    }


def build_cost_report(
    db: RunDatabase,
    run_id: str,
) -> dict[str, Any]:
    """Build the cost and latency record for one run, from the run database.

    The run's moves are read once, so the versions, report path and end all come
    from the same moment even if the run is still going.

    Args:
        db: The run database.
        run_id: The run to report on. It may still be running.

    Returns:
        A JSON-safe dict; the module docstring lists its fields.

    Raises:
        RunNotFoundError: If the run does not exist.
    """
    transitions = db.transitions(run_id)
    measured = db.measurements(run_id)
    ended = next((move for move in transitions if move.to_state in TERMINAL_STATES), None)
    errors = _last_outputs(transitions, State.AUDIT_RUN).get("model_error_episodes")
    agents = _agent_calls(db.agent_calls(run_id), db.handler_windows(run_id))
    return {
        "cost_report_version": COST_REPORT_VERSION,
        "run_id": run_id,
        "unit_of_work": "one comparison report",
        "ended_in": None if ended is None else str(ended.to_state),
        "end_reason": None if ended is None else ended.reason,
        "report_path": _last_outputs(transitions, State.INVESTIGATE).get("report_path"),
        **_versions(transitions, measured),
        "candidate_source": measured.candidate_source,
        "includes_training": measured.training_attempts > 0,
        "comparability": _comparability(measured),
        "end_to_end_s": measured.end_to_end_s,
        "person_wait_s": measured.person_wait_s,
        "machine_s": measured.machine_s,
        "spend_meaning": dict(SPEND_MEANING),
        "handler_runs": measured.handler_runs,
        "comparison": {
            **_bucket(measured, training=False),
            GPU_BASIS_KEY: _gpu_basis(transitions),
        },
        "training": {
            **_bucket(measured, training=True),
            "training_attempts": measured.training_attempts,
            "training_retries": measured.training_retries,
            "model_switches": measured.model_switches,
        },
        "by_state": _by_state(measured),
        "failed_cases_and_retries": {
            "model_error_episodes": errors,
            "training_retries": measured.training_retries,
        },
        "unreported_usage": list(dict.fromkeys(str(s) for s in measured.unreported_usage)),
        "spend_is_complete": not measured.unreported_usage and not agents["total"]["unpriced"],
        "agent_calls": agents,
        "auditor": _auditor(_last_outputs(transitions, State.INVESTIGATE)),
        "eval_builder": {
            name: _last_outputs(transitions, State.EVAL_DRAFT).get(key)
            for name, key in EVAL_BUILDER_FIELDS.items()
        },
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
    """One terminal line for a group of spend fields. Marks an incomplete group."""
    missing = spend["unreported_handler_runs"]
    if spend["total_usd"] is None:
        return (
            f"{label}: {spend['elapsed_s']:.3f} s, spend UNKNOWN "
            f"(none of its {missing} handler runs reported usage)"
        )
    line = (
        f"{label}: {spend['elapsed_s']:.3f} s, hosted ${spend['hosted_api_usd']:.4f}, "
        f"gpu ${spend['gpu_usd']:.4f}, total ${spend['total_usd']:.4f}, "
        f"tokens in {spend['input_tokens']} out {spend['output_tokens']}"
    )
    if spend.get(GPU_BASIS_KEY) == GPU_BASIS_EPISODE_SECONDS:
        line += (
            " [gpu: EPISODE SECONDS ONLY, not model loading, serving checks or idle server time]"
        )
    if spend["spend_is_complete"]:
        return line
    return f"{line} (INCOMPLETE: {missing} handler runs reported no usage; lower bound)"


def _version_lines(
    report: dict[str, Any],
) -> list[str]:
    """The lines that say which versions the numbers belong to."""
    suite = report["suite_ref"]
    if report["suite_frozen"] is False:
        suite = f"{suite} (DRAFT SUITE, not frozen)"
    elif report["suite_frozen"] is True:
        suite = f"{suite} (frozen)"
    lines = [
        f"versions: base_revision {report['base_revision']}, "
        f"config_revision {report['config_revision']}",
        f"suite: {suite}, state machine {report['state_machine_version']}",
    ]
    if report["report_path"] is not None:
        lines.append(f"report: {report['report_path']}")
    return lines


def _state_table(
    report: dict[str, Any],
) -> list[str]:
    """A compact table: one row per state that had a handler run."""
    lines = ["by state (state, handler runs, seconds, total usd):"]
    for state, spend in report["by_state"].items():
        usd = "unknown" if spend["total_usd"] is None else f"${spend['total_usd']:.4f}"
        lines.append(f"  {state:<18} {spend['handler_runs']:>3}  {spend['elapsed_s']:>8.3f}  {usd}")
    return lines


def _tokens(
    count: int | None,
) -> str:
    return "unknown" if count is None else str(count)


def _agent_lines(
    agent_calls: dict[str, Any],
) -> list[str]:
    """Every agent call in total, then a labeled table by state (not handler runs)."""
    total = agent_calls["total"]
    if not total["calls"]:
        return ["agent calls: none"]
    lines = [
        f"agent calls: {total['calls']} ({total['failed']} failed, {total['unpriced']} unpriced), "
        f"{total['seconds']:.3f} s, tokens in {_tokens(total['input_tokens'])} out "
        f"{_tokens(total['output_tokens'])}, models {', '.join(total['models'])}, on "
        f"{', '.join(total['instances'])}",
        "agent calls by state (state, calls, failed, unpriced, seconds, tokens in/out):",
    ]
    for state, part in agent_calls["by_state"].items():
        lines.append(
            f"  {state:<18} {part['calls']:>3} {part['failed']:>3} {part['unpriced']:>3}  "
            f"{part['seconds']:>8.3f}  {_tokens(part['input_tokens'])}/"
            f"{_tokens(part['output_tokens'])}"
        )
    return lines


def format_cost_report(
    report: dict[str, Any],
) -> str:
    """A short plain-text view of a cost report, for the terminal.

    Args:
        report: What build_cost_report returned.

    Returns:
        Several lines. Training is on its own line. A run with incomplete spend, a
        draft suite, or no report says so.
    """
    training = report["training"]
    ended = report["ended_in"] or "still running"
    reason = report["end_reason"] or "no reason yet"
    lines = [
        f"run {report['run_id']} ({report['unit_of_work']})",
        f"ended in: {ended} ({reason})",
        f"models: requested {report['requested_model']}, final {report['final_model']}",
        *_version_lines(report),
        f"machine time: {report['machine_s']:.3f} s (the latency number)",
        f"end to end: {report['end_to_end_s']:.3f} s, of which waiting for a person "
        f"{report['person_wait_s']:.3f} s",
        _spend_line("comparison", report["comparison"]),
        _spend_line("training (separate)", training),
        f"training attempts {training['training_attempts']}, retries "
        f"{training['training_retries']}, model switches {training['model_switches']}",
        *_state_table(report),
        *_agent_lines(report["agent_calls"]),
        f"comparability: {report['comparability']}",
        "setup and model loading: not measured in a run (see benchmarks/README.md)",
    ]
    if not report["spend_is_complete"]:
        states = ", ".join(report["unreported_usage"]) or "none"
        unpriced = report["agent_calls"]["total"]["unpriced"]
        lines.append(
            f"SPEND INCOMPLETE: no usage reported by {states}; {unpriced} agent calls unpriced; "
            "totals are a lower bound"
        )
    if report["report_path"] is None:
        lines.append("NO REPORT: this run did not produce a comparison report")
    return "\n".join(lines)
