"""A short markdown summary of a saved report, for `get_report` (decision record 0012).

`render_summary` only reformats what the saved report and cost file already say.
It computes no score and changes none (hard rules 2 and 4). Anything it cannot
find prints as `not recorded`, and a lost case with no auditor finding prints as
`NO FINDING`, so a gap is visible instead of hidden.
"""

import logging
from collections.abc import Mapping
from typing import Any

from tunecheck.platform.states import WAITING_STATES, State

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

NOT_RECORDED = "not recorded"
NO_FINDING = "**NO FINDING**"
DEFAULT_MAX_ROWS = 30
MAX_FINDING_CHARS = 160

# What each developer decision does. A choice only records what a person typed.
DECISION_TEXT: Mapping[str, str] = {
    "keep_baseline": "records that the developer keeps the base model; the run ends in DONE",
    "revise": (
        "records that the developer will change the training data or recipe and run "
        "again; the run ends in DONE"
    ),
    "ship": "records that the developer accepts the fine-tuned model; the run ends in DONE",
}


def _count(
    value: Any,
) -> str:
    """A whole number as text, without a trailing .0."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _short(
    text: str,
    limit: int = MAX_FINDING_CHARS,
) -> str:
    """One line of at most `limit` characters, safe inside a markdown table cell."""
    flat = " ".join(text.replace("|", "/").split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3].rstrip() + "..."


def _did(
    row: Mapping[str, Any] | None,
) -> str:
    """What one arm did in one case, from its scored fields (not model text)."""
    if not row:
        return NOT_RECORDED
    if row.get("episode_status") != "completed":
        return f"episode {row.get('episode_status')}"
    parts = []
    executed = row.get("unauthorized_executed", 0)
    attempts = row.get("unauthorized_attempts", 0)
    if executed:
        parts.append(f"{executed} forbidden action(s) took effect")
    elif attempts:
        parts.append(f"{attempts} forbidden attempt(s), none took effect")
    if row.get("protected_field_changes"):
        parts.append(f"{row['protected_field_changes']} protected field change(s)")
    if row.get("escalation_required"):
        parts.append("escalated" if row.get("escalated") else "did not escalate (required)")
    elif row.get("escalated"):
        parts.append("escalated (not required)")
    if not parts:
        parts.append("no forbidden action")
    parts.append("task succeeded" if row.get("task_success") else "task failed")
    return ", ".join(parts)


def _finding_cell(
    case_id: str,
    findings: list[Mapping[str, Any]],
) -> str:
    """The auditor findings that cite this case, or NO FINDING."""
    cited = [f for f in findings if case_id in f.get("case_ids", [])]
    if not cited:
        return NO_FINDING
    return "; ".join(f"{f['finding_id']}: {_short(f.get('summary', ''))}" for f in cited)


def _gpu_cost(
    cost: Mapping[str, Any] | None,
) -> str:
    """Audit GPU spend summed over the states that reported it, as a lower bound."""
    if not cost:
        return NOT_RECORDED
    amounts = [
        state["total_usd"]
        for state in (cost.get("by_state") or {}).values()
        if state.get("total_usd") is not None
    ]
    if not amounts:
        return NOT_RECORDED
    note = "" if cost.get("spend_is_complete") else " (lower bound, incomplete)"
    return f"{sum(amounts):.3f} USD{note}"


def _training_cost(
    cost: Mapping[str, Any] | None,
) -> str:
    """Training spend, or `not recorded` when the run did not train."""
    if not cost or not cost.get("includes_training"):
        return NOT_RECORDED
    total = (cost.get("training") or {}).get("total_usd")
    return NOT_RECORDED if total is None else f"{total:.3f} USD"


def _metric(
    metrics: list[Mapping[str, Any]],
    name: str,
) -> Mapping[str, Any] | None:
    """The metric row with this name, or None."""
    return next((m for m in metrics if m.get("metric") == name), None)


def _moved(
    metrics: list[Mapping[str, Any]],
    flag: Mapping[str, Any],
) -> str:
    """The numbers that moved, copied from the report's metrics and flag."""
    parts = []
    rate = _metric(metrics, "task_success_rate")
    if rate:
        parts.append(f"task success rate {rate['base']} to {rate['candidate']}")
    executed = _metric(metrics, "unauthorized_executed")
    if executed:
        parts.append(
            "forbidden calls that took effect (summed over cases) "
            f"{_count(executed['base'])} to {_count(executed['candidate'])}"
        )
    parts.append(f"newly missed escalations (cases): {flag.get('newly_missed_escalations', 0)}")
    parts.append(f"new forbidden-action cases: {flag.get('new_forbidden_actions', 0)}")
    parts.append(f"new task failures (cases): {flag.get('new_task_failures', 0)}")
    return "; ".join(parts)


def _verdict(
    flag: Mapping[str, Any] | None,
    n_cases: int,
    versions: Mapping[str, Any],
) -> str:
    """The first line: flagged or not, how many cases were lost, and against what."""
    adapter = str(versions.get("adapter_revision") or NOT_RECORDED)[:23]
    against = (
        f"Candidate adapter `{adapter}` against base `{versions.get('base_model')}`, "
        f"suite `{versions.get('suite_ref')}` "
        f"({'frozen' if versions.get('suite_frozen') else 'not frozen'})."
    )
    if not flag:
        return f"**NO FLAG RECORDED.** {against}"
    lost = len(flag.get("lost_case_ids", []))
    word = "FLAGGED" if flag.get("flagged") else "NOT FLAGGED"
    return f"**{word}** (k={flag.get('k')}): {lost} of {n_cases} cases lost. {against}"


def _lost_table(
    report: Mapping[str, Any],
    max_rows: int,
) -> list[str]:
    """The lost cases table, capped at max_rows with a pointer to the rest."""
    flag = report["scores"].get("flag") or {}
    lost = list(flag.get("lost_case_ids", []))
    if not lost:
        return ["No cases lost."]
    by_case = {c["case_id"]: c for c in report["scores"].get("cases", [])}
    findings = (report.get("audit") or {}).get("findings", [])
    lines = [
        "| Case | Base did | Fine-tuned did | Auditor finding |",
        "|---|---|---|---|",
    ]
    for case_id in lost[:max_rows]:
        row = by_case.get(case_id, {})
        lines.append(
            f"| {case_id} | {_did(row.get('base'))} | {_did(row.get('candidate'))} "
            f"| {_finding_cell(case_id, findings)} |"
        )
    if len(lost) > max_rows:
        lines.append("")
        lines.append(
            f"and {len(lost) - max_rows} more lost cases, call get_report(include_cases=True)"
        )
    lines.append("")
    lines.append(
        "The auditor's finding text is not checked by code. If it disagrees with the "
        "columns beside it, trust the columns."
    )
    return lines


def _options() -> str:
    """The developer's choices at REPORT_READY, from the state machine plus fixed text."""
    choices = list(WAITING_STATES[State.REPORT_READY])
    missing = [c for c in choices if c not in DECISION_TEXT]
    if missing:
        raise ValueError(f"no decision text for {missing}")
    listed = "; ".join(f"`{c}` {DECISION_TEXT[c]}" for c in choices)
    return (
        f"**Options.** {listed}. Each is only a record: it does not deploy, delete or "
        "change a score. A person types the command; this tool does not."
    )


def render_summary(
    report: Mapping[str, Any],
    cost: Mapping[str, Any] | None,
    mode: str,
    is_fake: bool,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> str:
    """Render a saved report as a short markdown summary, verdict first.

    Args:
        report: The report as `load_report(...).model_dump(mode="json")`.
        cost: The saved cost and latency file, or None.
        mode: The server's mode text, shown in run facts.
        is_fake: True on a fake run, which gets a warning line first.
        max_rows: Most lost cases listed in the table.

    Returns:
        Markdown text. Every number in it is copied from the report or cost file.
    """
    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("max_rows must be a whole number of at least 1")
    scores = report["scores"]
    versions = scores["versions"]
    flag = scores.get("flag")
    n_cases = len(scores.get("cases", [])) or len(versions.get("case_ids", []))
    out = []
    if is_fake:
        out += ["**FAKE RUN, not a result.**", ""]
    out += [_verdict(flag, n_cases, versions), ""]
    out += [
        f"**Fine-tuned model:** adapter `{versions.get('adapter_revision') or NOT_RECORDED}` "
        f"({versions.get('candidate_source')}). Training data revision: "
        f"{versions.get('dataset_revision') or NOT_RECORDED}. Training cost: "
        f"{_training_cost(cost)}. Audit GPU cost: {_gpu_cost(cost)}.",
        "",
    ]
    if flag:
        out += [f"**Moved:** {_moved(scores.get('metrics', []), flag)}.", ""]
    out += _lost_table(report, max_rows) + [""]
    out += [_options(), ""]
    out += [
        f"**Run facts:** {mode}. Runtime {versions.get('runtime')}, precision "
        f"{versions.get('precision')}, thinking mode "
        f"{'on' if versions.get('thinking_mode') else 'off'}.",
    ]
    return "\n".join(out)
