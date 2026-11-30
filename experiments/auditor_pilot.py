"""The auditor pilot for decision 0009: does the agents' model finish its audits?

Runs the auditor on the agents' model (set in .env, see tunecheck.audit.openai_auditor) on
Sandbox's two scripted fakes, a number of times each, and writes one summary. The pass rule
Audit proposed on #124: at least 8 of 10 audits are `investigated` (the model's findings were
accepted, not a fallback). The rule's numbers are arguments, because the team sets them.

    uv run python -m experiments.auditor_pilot --out runs/auditor-pilot \\
        --runs 5 --max-steps 20 --max-tokens 150000 --pass-at 8

Why 150000: in the Dec 1 pilot on Gemma 4 E4B, the 5 audits of the unchanged fake each used
about 86k tokens and submitted on step 20 of 20, so a 60000 cap would have ended them in a
fallback. On prompt v10, 5 audits of a regressed candidate used 106k to 119k tokens, one
only 192 under a 120000 cap (laptop runs, not a server pilot). The cap counts every
turn's whole input, summed over the audit, so it does not conflict with the server's 16k
context, which limits each single prompt.

What it measures and what it does not:
- It counts outcomes from each audit's audit-run.json: investigated, fallback (with the
  stop reason), or a server failure (no report saved). Every audit is kept and counted.
- It reports turns, tokens and refused submissions per audit, for the budget the team fixes.
- It does not judge whether the findings are right. That is eval 3, on real reports.
- The fakes are scripted, so every audit of a kind sees the same comparison. Differences
  between repeats come from the model and the server alone.
"""

import argparse
import json
import logging
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tunecheck.audit import (
    AUDIT_RUN_VERSION,
    AuditorModel,
    AuditorServerError,
    auditor_model_from_env,
    llm_auditor,
    load_audit_run,
    write_report,
)
from tunecheck.audit.auditor import AUDITOR_PROMPT_VERSION
from tunecheck.sandbox.fakes import fake_comparison

logger = logging.getLogger(__name__)

FAKES = ("regressed", "unchanged")
SUMMARY_FILE = "summary.json"
# k for the fakes, the dev value DESIGN gives ("Choices made by Audit", item 1). The fakes
# are workflow 1's draft suite, so a flag is needed for the auditor to explain one.
DEV_K = 2


def _audit_one(
    run_dir: Path,
    kind: str,
    model_for: Callable[[], AuditorModel],
    max_steps: int,
    max_tokens: int,
    k: int,
) -> dict[str, Any]:
    """Build one fake comparison, audit it, and say how the audit went."""
    comparison = fake_comparison(kind, run_id=f"pilot-{run_dir.name}", out_dir=run_dir)
    suite_ref = comparison.base.suite_ref
    try:
        write_report(
            run_dir,
            candidate_source="imported",
            dataset_revision=None,
            sealed_mapping_sha256=None,
            auditor=llm_auditor(model_for, max_steps=max_steps, max_tokens=max_tokens),
            k=k,
        )
    except AuditorServerError as error:
        logger.warning(f"{run_dir.name}: server failure, no report saved: {error}")
        return {
            "run": run_dir.name,
            "fake": kind,
            "suite_ref": suite_ref,
            "outcome": "server_error",
            "reason": str(error),
        }
    record = load_audit_run(run_dir)
    return {
        "run": run_dir.name,
        "fake": kind,
        "suite_ref": suite_ref,
        "outcome": "investigated" if record.investigated else "fallback",
        "reason": record.stop_reason,
        "auditor_model": record.auditor_model,
        "steps": record.steps,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "rejected_submissions": record.rejected_submissions,
    }


def _spread(
    values: list[int],
) -> dict[str, float | int] | None:
    """Median, lowest and highest, or None when there is nothing to describe."""
    if not values:
        return None
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def _summary(
    audits: list[dict[str, Any]],
    pass_at: int,
    settings: dict[str, Any],
    stopped_early: str | None = None,
) -> dict[str, Any]:
    """Count the outcomes, describe the cost, and apply the pass rule.

    stopped_early is the error that ended the pilot before every audit ran, if any. The
    audits that did run are still counted, and a pilot that stopped early never passes.
    """
    finished = [a for a in audits if a["outcome"] != "server_error"]
    investigated = sum(a["outcome"] == "investigated" for a in audits)
    by_fake = {
        fake: {
            outcome: sum(a["fake"] == fake and a["outcome"] == outcome for a in audits)
            for outcome in ("investigated", "fallback", "server_error")
        }
        for fake in FAKES
    }
    models = sorted({a["auditor_model"] for a in finished})
    return {
        "rule": f"pass if at least {pass_at} of {len(audits)} audits are investigated",
        "passed": stopped_early is None and investigated >= pass_at,
        "stopped_early": stopped_early,
        "investigated": investigated,
        "audits": len(audits),
        "by_fake": by_fake,
        "fallback_reasons": sorted({a["reason"] for a in audits if a["outcome"] == "fallback"}),
        "server_errors": [a["reason"] for a in audits if a["outcome"] == "server_error"],
        "steps": _spread([a["steps"] for a in finished]),
        "tokens": _spread([a["input_tokens"] + a["output_tokens"] for a in finished]),
        "rejected_submissions": sum(a["rejected_submissions"] for a in finished),
        "auditor_models": models,
        "suite_refs": sorted({a["suite_ref"] for a in audits}),
        "auditor_prompt_version": AUDITOR_PROMPT_VERSION,
        "audit_run_version": AUDIT_RUN_VERSION,
        "settings": settings,
        "runs": audits,
    }


def _save(
    out_dir: Path,
    summary: dict[str, Any],
) -> None:
    """Write the summary beside the audits."""
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_pilot(
    out_dir: Path,
    model_for: Callable[[], AuditorModel],
    *,
    runs: int,
    max_steps: int,
    max_tokens: int,
    pass_at: int,
    k: int = DEV_K,
) -> dict[str, Any]:
    """Audit each fake `runs` times on the model model_for gives, and save the summary.

    Args:
        out_dir: A new folder; one subfolder per audit, plus summary.json.
        model_for: Gives a fresh AuditorModel for each audit (auditor_model_from_env).
        runs: Audits per fake, at least 1.
        max_steps: Most model turns per audit.
        max_tokens: Most input plus output tokens per audit.
        pass_at: Investigated audits needed to pass, from 1 to 2 * runs.
        k: Lost cases that flag the candidate.

    Returns:
        The summary, also written to out_dir/summary.json.

    Raises:
        FileExistsError: If out_dir exists, so two pilots are never mixed.
        Exception: Anything an audit raises other than a server failure (a 4xx is a
            configuration mistake), after a partial summary of the audits that ran is
            written with `stopped_early` set.
        ValueError: If a count is out of range. A cap below 1 is refused by llm_auditor
            before any audit runs.
    """
    for name, value in (("runs", runs), ("pass_at", pass_at), ("k", k)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")
    if pass_at > runs * len(FAKES):
        raise ValueError(f"pass_at {pass_at} is more than the {runs * len(FAKES)} audits")
    llm_auditor(model_for, max_steps=max_steps, max_tokens=max_tokens)  # Checks the caps now.
    out_dir.mkdir(parents=True, exist_ok=False)
    settings = {"runs": runs, "max_steps": max_steps, "max_tokens": max_tokens, "k": k}
    audits: list[dict[str, Any]] = []
    try:
        for kind in FAKES:
            for index in range(1, runs + 1):
                run_dir = out_dir / f"{kind}-{index}"
                audits.append(_audit_one(run_dir, kind, model_for, max_steps, max_tokens, k))
    except Exception as error:
        # A configuration mistake (a 4xx) ends the pilot; keep what ran, then re-raise.
        stopped = f"{type(error).__name__}: {error}"
        _save(out_dir, _summary(audits, pass_at, settings, stopped_early=stopped))
        raise
    summary = _summary(audits, pass_at, settings)
    _save(out_dir, summary)
    return summary


def main() -> None:
    """Run the pilot on the agents' model from .env, and print the verdict."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Run the auditor pilot (decision 0009).")
    parser.add_argument("--out", type=Path, required=True, help="A new folder for the pilot")
    parser.add_argument("--runs", type=int, required=True, help="Audits per fake")
    parser.add_argument("--max-steps", type=int, required=True, help="Most turns per audit")
    parser.add_argument("--max-tokens", type=int, required=True, help="Most tokens per audit")
    parser.add_argument("--pass-at", type=int, required=True, help="Investigated audits to pass")
    parser.add_argument("--k", type=int, default=DEV_K, help="Lost cases that flag (dev: 2)")
    args = parser.parse_args()
    try:
        auditor_model_from_env()  # Refuse missing settings before building anything.
        summary = run_pilot(
            args.out,
            auditor_model_from_env,
            runs=args.runs,
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            pass_at=args.pass_at,
            k=args.k,
        )
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    verdict = "PASSED" if summary["passed"] else "DID NOT PASS"
    logger.info(
        f"{verdict}: {summary['investigated']} of {summary['audits']} audits investigated "
        f"({summary['rule']}); summary in {args.out / SUMMARY_FILE}"
    )


if __name__ == "__main__":
    main()
