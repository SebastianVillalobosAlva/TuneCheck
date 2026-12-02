"""Run an eval against TuneCheck and report scores with confidence intervals.

Run it:
    uv run python -m evals.harness                       # the pipeline check (default)
    uv run python -m evals.harness --dataset candidates_calibration --k 2 --m 3
    uv run python -m evals.harness --dataset pipeline --limit 2 --out /tmp/pipeline.json
    uv run python -m evals.harness --dataset eval_set    # the code scorer against people
    uv run python -m evals.harness --rows evals/results/eval2-pilot-<date>/rows.jsonl --k 2 --m 3

Eval 2 (detection and false alarms, the headline) lives in evals/detection.py and
runs here, one run per `--dataset` (evals/DESIGN.md, "How it lands in the course
harness"). `scorer_agreement` (eval 1, evals/scorer_agreement.py) and `findings`
(eval 3, evals/findings.py) run here too, from their locked dataset files. The
course's eval-set shape (`load_dataset`, `run_one`, `evaluate`) is eval 1 item by
item: dataset/eval_set.jsonl holds one frozen case per prompt variant
(evals/eval_set.py), `run_one` says whether the code scorer agreed with two
people on it, and evals/baseline.py asks the same of one LLM call.

The default run is the pipeline check on scripted fakes. It never reads
`candidates_final.jsonl`, whose labels stay locked until the final numbers are
recorded, and its results go to `evals/results/pipeline/`, out of the score history.

`--rows` runs eval 2 on a rows file anywhere outside `evals/dataset/`, for a pilot that
must not borrow the calibration or final name (experiments/eval2-pilot.md). Its results
go beside the rows file as rows-<stamp>.json unless `--out` says otherwise, never in
`evals/results` itself, and record the dataset as "rows" with its repo-relative path.

Why the confidence interval is not optional: a rate without n beside it cannot be
compared to anything. Twenty questions cannot separate 80 percent from 60 percent,
and a reviewer who sees a bare percentage assumes the worst.
"""

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.detection import CandidateRow, load_candidates, render_report, run_eval2
from evals.pipeline_check import (
    PIPELINE_K,
    PIPELINE_M,
    build_pipeline_rows,
    pipeline_header,
)
from evals.stats import DEFAULT_CONFIDENCE, Z_SCORES, format_rate, wilson_interval

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

DATASET_PATH: Path = Path("evals/dataset/eval_set.jsonl")
RESULTS_DIR: Path = Path("evals/results")
DATASET_DIR: Path = Path("evals/dataset")
ROWS_DATASET = "rows"
# The repo root, so --rows checks and records paths the same way from any working folder.
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
PIPELINE_DIR_NAME = "pipeline"
CANDIDATE_DATASETS: tuple[str, ...] = ("candidates_calibration", "candidates_final")
LABEL_DATASETS: tuple[str, ...] = ("scorer_agreement", "findings")
EVAL_SET_DATASET = "eval_set"
# Eval 1's joined labels, which the course eval set (dataset/eval_set.jsonl) attaches to.
LABELS_PATH: Path = DATASET_DIR / "scorer_agreement.jsonl"


def _wilson_interval(
    successes: int,
    n: int,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion (see evals.stats.wilson_interval).

    Kept under this name because other evals import it. It is the same function
    as evals.stats.wilson_interval, so the two cannot disagree at n = 0.

    Args:
        successes: Number of successes.
        n: Number of trials.
        confidence: Confidence level. One of the keys of Z_SCORES.

    Returns:
        The (low, high) bounds as proportions, or None when n is 0. There is no
        rate to bound with no trials; do not print it as "0% to 0%".

    Raises:
        ValueError: If confidence is not one of the keys of Z_SCORES.

    Example:
        >>> low, high = _wilson_interval(137, 200)
        >>> round(low, 3), round(high, 3)
        (0.618, 0.745)
    """
    return wilson_interval(successes, n, confidence)


def _summarize(
    records: list[dict],
    confidence: float,
) -> dict:
    """Aggregate per-example records into the numbers you put in the paper.

    With no records there is no rate: score, ci_low, ci_high and the latency
    percentiles are None, never 0.

    Args:
        records: One dict per example, each with a boolean "correct" key and a
            float "scoring_latency_s" key (the time to score the example, not the
            time a model took to answer it).
        confidence: Confidence level for the interval.

    Returns:
        A summary dict with n, the score, the interval, and scoring-time
        percentiles (scoring_latency_p50_s, scoring_latency_p95_s). These time the
        scorer, not a model; quote machine_s from the cost report as latency.
    """
    n = len(records)
    successes = sum(1 for r in records if r.get("correct"))
    interval = _wilson_interval(successes, n, confidence)

    latencies = sorted(r.get("scoring_latency_s", 0.0) for r in records)

    def pct(q: float) -> float | None:
        if not latencies:
            return None
        return latencies[min(len(latencies) - 1, int(q * len(latencies)))]

    return {
        "n": n,
        "successes": successes,
        "score": successes / n if n else None,
        "confidence": confidence,
        "ci_low": interval[0] if interval else None,
        "ci_high": interval[1] if interval else None,
        "scoring_latency_p50_s": pct(0.50),
        "scoring_latency_p95_s": pct(0.95),
    }


def _write_results(
    summary: dict,
    records: list[dict],
    label: str,
    out_path: Path | None,
) -> Path:
    """Write a timestamped results file and return where it went.

    Args:
        summary: Output of _summarize.
        records: Per-example records.
        label: What produced these numbers, for example "system" or "baseline".
        out_path: Explicit destination, or None to auto-name inside RESULTS_DIR.

    Returns:
        The path written.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_path or RESULTS_DIR / f"{label}-{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "label": label,
        "timestamp_utc": stamp,
        "summary": summary,
        "records": records,
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def _report(
    summary: dict,
    label: str,
) -> None:
    """Print the summary in the shape the paper needs.

    Args:
        summary: Output of _summarize.
        label: What produced these numbers.
    """
    print(f"\n{label}")
    if summary["n"] == 0:
        print(f"  {format_rate(0, 0, summary['confidence'])}")
        return
    pct = int(summary["confidence"] * 100)
    print(f"  score      : {summary['score']:.3f} (n={summary['n']})")
    print(f"  {pct}% CI    : {summary['ci_low']:.3f} to {summary['ci_high']:.3f}")
    print(
        "  scoring time (the scorer, not a model): "
        f"p50 {summary['scoring_latency_p50_s']:.2f}s, "
        f"p95 {summary['scoring_latency_p95_s']:.2f}s"
    )
    print(
        f"\n  for the paper: {summary['score'] * 100:.1f}% "
        f"(n={summary['n']}, {pct}% CI "
        f"{summary['ci_low'] * 100:.1f}-{summary['ci_high'] * 100:.1f})"
    )


def load_dataset(
    path: Path = DATASET_PATH,
    limit: int | None = None,
    labels_path: Path = LABELS_PATH,
    allow_unsettled: bool = False,
) -> list[dict]:
    """Load the eval set's labelled items: eval 1, one per (case, prompt variant).

    Each item of dataset/eval_set.jsonl is a frozen workflow 1 case under one prompt
    variant (evals/eval_set.py). It counts only once dataset/scorer_agreement.jsonl
    holds one labelled episode for it: then the row carries the scorer's six answers
    and, as `expected`, the people's settled six answers. Items still awaiting labels
    are logged and left out, never scored. Provenance is in evals/dataset/README.md.

    Args:
        path: Path to the JSONL eval set.
        limit: Stop after this many labelled rows, for a fast loop while developing.
        labels_path: Eval 1's joined labels. A missing file means no labels yet.
        allow_unsettled: Leave out episodes two labelers split on, instead of raising.

    Returns:
        The labelled rows, in item order. Empty until people have labelled episodes.

    Raises:
        FileNotFoundError: If the eval set does not exist yet.
        ValueError: If the eval set or the labels are malformed, or labels are unsettled.
    """
    # Imported here: evals._labels imports this module, so a top-level import would loop.
    from evals.eval_set import load_labelled

    if not path.exists():
        raise FileNotFoundError(
            f"No eval set at {path}. Build it with `uv run python -m evals.eval_set build`."
        )
    rows, status = load_labelled(path, labels_path, allow_unsettled=allow_unsettled)
    logger.info(
        f"eval set {path}: {status['items']} items, {status['labelled']} labelled, "
        f"{len(status['awaiting_labels'])} awaiting labels"
    )
    return rows[:limit] if limit is not None else rows


def run_one(
    row: dict,
) -> tuple[Any, bool]:
    """The system's answer on one labelled item: what the code scorer said, beside the people.

    The system under test in eval 1 is the code scorer (hard rule 2). Its answers were
    recorded from the episode's ScoreRecord when the labeling sheet was built
    (evals.scorer_agreement.scorer_rows), under the scorer version the row records, so
    no model is called here. The item is correct only if the scorer agrees with the
    people on all six answers, counts read as yes above zero (evals.eval_set.compare_answers).
    When the scorer misreads a trace, the item counts as wrong and `agrees` names
    the question it got wrong. The per-question recall and precision, eval 1's headline,
    come from `--dataset scorer_agreement`.

    Args:
        row: One labelled row from load_dataset.

    Returns:
        A tuple of ({"answers": the scorer's six answers, "agrees": per answer}, correct).

    Raises:
        ValueError: If the row has no labels (it is still awaiting people).
    """
    if "scorer_answers" not in row or "expected" not in row:
        raise ValueError(f"item {row.get('id')} has no labels yet; only labelled items are run")
    from evals.eval_set import compare_answers

    agrees = compare_answers(row["scorer_answers"], row["expected"])
    return {"answers": row["scorer_answers"], "agrees": agrees}, all(agrees.values())


def evaluate(
    rows: list[dict],
    runner: Callable[[dict], tuple[Any, bool]] = run_one,
    label: str = "system",
    confidence: float = DEFAULT_CONFIDENCE,
    stop_on: tuple[type[Exception], ...] = (),
) -> tuple[dict, list[dict]]:
    """Run every example through a runner and collect per-example records.

    Shared by the harness and the baseline, so both are scored identically. That
    is the point of a baseline: same set, same scorer, different system.

    Args:
        rows: Eval examples.
        runner: Callable taking a row and returning (output, correct).
        label: What is being evaluated, for logging.
        confidence: Confidence level for the interval.
        stop_on: Exceptions that stop the run instead of failing one example, for
            failures that say nothing about the system, such as a model server down.

    Returns:
        A tuple of (summary, records).

    Raises:
        Exception: Any exception of a type in stop_on, as the runner raised it.
    """
    records: list[dict] = []

    for index, row in enumerate(rows, start=1):
        started = time.time()
        try:
            output, correct = runner(row)
            error = None
        except stop_on:
            raise
        except Exception as exc:  # noqa: BLE001 - a crash is a failed example
            logger.exception(f"{label}: example {row.get('id', index)} raised")
            output, correct, error = None, False, str(exc)

        records.append(
            {
                "id": row.get("id", str(index)),
                "input": row.get("input"),
                "expected": row.get("expected"),
                "output": output,
                "correct": bool(correct),
                "scoring_latency_s": round(time.time() - started, 3),
                "error": error,
            }
        )

        if index % 10 == 0:
            logger.info(f"{label}: {index}/{len(rows)} done")

    return _summarize(records, confidence), records


def _sha256_file(
    path: Path,
) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    """The repo's HEAD commit, or None if git is not available here."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip() or None


def _pooled_row_agreement(
    results: dict[str, Any],
    confidence: float,
) -> dict[str, Any]:
    """The template's single score: rows where the flag agrees with the label at m.

    This is NOT the headline. It pools detection and false alarms, counts rows
    instead of candidates, and hides which of the two failed. It is here so the
    course's single-score shape exists, labelled as such.
    """
    m = results["m"]
    records = []
    for row in results["comparisons"]:
        lost = row["verification_lost_cases"]
        if row["kind"] == "unchanged_control" or lost is None:
            continue
        records.append(
            {
                "id": f"{row['candidate_id']}/{row['workflow']}",
                "correct": row["flagged"] == (lost >= m),
            }
        )
    note = "pools detection and false alarms and counts rows, not candidates"
    if not records:
        # Nothing was counted: no rate and no interval, as "no rate (n=0)" elsewhere.
        return {
            "not_the_headline": note,
            "n": 0,
            "successes": 0,
            "score": None,
            "confidence": confidence,
            "ci_low": None,
            "ci_high": None,
            "text": format_rate(0, 0, confidence),
        }
    return {"not_the_headline": note, **_summarize(records, confidence)}


def _results_path(
    out_path: Path | None,
    dataset: str,
    stamp: str,
) -> Path:
    """Where a run's file goes.

    A pipeline check or a --rows pilot may never land in evals/results itself, which
    holds the score history. A pipeline check defaults to evals/results/pipeline/; a
    pilot's default (beside its rows file) is set by run_dataset and checked here.
    """
    if dataset == "pipeline":
        path = out_path or RESULTS_DIR / PIPELINE_DIR_NAME / f"{stamp}.json"
        where = f"write it under {RESULTS_DIR / PIPELINE_DIR_NAME}"
    elif dataset == ROWS_DATASET and out_path is not None:
        path = out_path
        where = "keep the rows file in a folder of its own"
    else:
        return out_path or RESULTS_DIR / f"{dataset}-{stamp}.json"
    if path.resolve().parent == RESULTS_DIR.resolve():
        raise ValueError(
            f"a {dataset} run is out of the score history: {where}, not in {RESULTS_DIR} itself"
        )
    return path


def _inside_dataset_dir(
    rows_path: Path,
) -> bool:
    """Whether the given or the resolved path has evals/dataset among its parents.

    Compared with samefile, not by name, so a different spelling or letter case (macOS
    disks ignore case), a relative path from another folder, or a link inside
    evals/dataset that points elsewhere all still count as inside it.
    """
    folders = [f for f in (DATASET_DIR, REPO_ROOT / "evals" / "dataset") if f.is_dir()]
    parents = {*rows_path.absolute().parents, *rows_path.resolve().parents}
    return any(p.is_dir() and p.samefile(f) for p in parents for f in folders)


def check_rows_file(
    rows_path: Path,
) -> Path:
    """Check a --rows file and return it resolved.

    The file must exist, be a file, sit inside the repo (so the results can name it
    relative to the repo root), and not be in evals/dataset, whose files --dataset reads
    and DESIGN commits only when labels lock. The check is the same from any working folder.

    Raises:
        ValueError: Naming which of these the file breaks.
    """
    if not rows_path.exists():
        raise ValueError(f"{rows_path} does not exist")
    if not rows_path.is_file():
        raise ValueError(f"{rows_path} is not a file")
    resolved = rows_path.resolve()
    if not resolved.is_relative_to(REPO_ROOT):
        raise ValueError(f"{rows_path} is outside the repo; keep it under evals/results")
    if _inside_dataset_dir(rows_path):
        raise ValueError(
            f"{rows_path} is in {DATASET_DIR}; run those files with --dataset, and keep a "
            "pilot's rows file beside its results instead"
        )
    return resolved


def _candidate_rows(
    dataset: str,
    rows_path: Path | None,
) -> tuple[Path, list[CandidateRow], dict[str, Any]]:
    """Load a candidates dataset or a checked --rows file: its folder, rows, and header."""
    if rows_path is not None:
        file, recorded = rows_path, str(rows_path.relative_to(REPO_ROOT))
    else:
        file = DATASET_DIR / f"{dataset}.jsonl"
        recorded = str(file)
    rows = load_candidates(file)
    return file.parent, rows, {"name": dataset, "path": recorded, "sha256": _sha256_file(file)}


def run_dataset(
    dataset: str,
    k: int | None,
    m: int | None,
    limit: int | None,
    confidence: float,
    out_path: Path | None,
    rows_path: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run eval 2 on the pipeline fakes or on a candidates file, and write the results.

    Args:
        dataset: "pipeline", "candidates_calibration", "candidates_final", or "rows"
            for a --rows file.
        k: Lost cases that flag a candidate. Fixed for the pipeline check.
        m: Verification lost cases that make a candidate regressed. Fixed for the pipeline check.
        limit: Only use the first rows.
        confidence: Interval confidence level.
        out_path: Where to write, or None for the default place (beside a rows file).
        rows_path: The rows file, already passed through check_rows_file. Given exactly
            when dataset is "rows".

    Returns:
        The results payload and the path it was written to.

    Raises:
        FileNotFoundError: If a candidates file does not exist.
        ValueError: If a row, comparison or output path is refused, or rows_path is given
            without dataset "rows" or the other way round.
    """
    if (dataset == ROWS_DATASET) != (rows_path is not None):
        raise ValueError(f"rows_path goes with dataset {ROWS_DATASET!r} and only with it")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if rows_path is not None:
        out_path = out_path or rows_path.parent / f"{ROWS_DATASET}-{stamp}.json"
    path = _results_path(out_path, dataset, stamp)
    header: dict[str, Any] = {"pipeline_check": False}
    with tempfile.TemporaryDirectory() as scratch:
        if dataset == "pipeline":
            k, m = PIPELINE_K, PIPELINE_M
            base_dir = Path(scratch)
            rows, kinds = build_pipeline_rows(base_dir)
            header = pipeline_header(kinds)
            header["dataset"] = {"name": "pipeline", "path": None, "sha256": None}
        else:
            base_dir, rows, header["dataset"] = _candidate_rows(dataset, rows_path)
        rows = rows[:limit] if limit is not None else rows
        results = run_eval2(rows, base_dir, k, m, confidence)
    payload = {
        "label": "eval2_detection",
        "timestamp_utc": stamp,
        "git_commit": _git_commit(),
        "limit": limit,
        **header,
        **results,
        "pooled_row_agreement": _pooled_row_agreement(results, confidence),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload, path


def _agreement_by_answer(
    records: list[dict],
    confidence: float,
) -> dict[str, str]:
    """Per answer, the share of items where the runner agreed with the people.

    An item whose runner raised counts as a disagreement on every answer, so a
    failure is never dropped. Items are not independent (one case appears under
    both prompt variants), so these intervals are narrower than they should be;
    eval 1's case-level rates (`--dataset scorer_agreement`) are the ones to quote.
    """
    from evals.eval_set import ANSWER_KEYS

    texts = {}
    for key in ANSWER_KEYS:
        agreed = sum(1 for r in records if r["output"] and r["output"]["agrees"].get(key))
        texts[key] = format_rate(agreed, len(records), confidence)
    return texts


def score_eval_set(
    rows: list[dict],
    status: dict[str, Any],
    runner: Callable[[dict], tuple[Any, bool]],
    label: str,
    confidence: float,
    out_path: Path | None,
    header: dict[str, Any] | None = None,
    stop_on: tuple[type[Exception], ...] = (),
) -> tuple[dict[str, Any], Path]:
    """Run a runner over the eval set's labelled items and write one results file.

    The scorer (run_one) and the LLM baseline (evals.baseline) both come through here,
    so they are scored on the same items by the same comparison.

    Args:
        rows: Labelled rows from load_dataset (with sheet views, for the baseline).
        status: The eval set's status from evals.eval_set.load_labelled.
        runner: Returns (output with "answers" and "agrees", correct) for one row.
        label: What produced the numbers: "scorer" or "baseline".
        confidence: Interval confidence level.
        out_path: Where to write, or None for evals/results/eval_set-<label>-<stamp>.json.
        header: Extra fields to record, such as the baseline's model and prompt.
        stop_on: Exceptions that stop the run instead of failing one item.

    Returns:
        The results payload and the path written.

    Raises:
        ValueError: If there are no labelled rows: a rate with n=0 is not written.
    """
    if not rows:
        raise ValueError("no labelled items: nothing to score (no rate, n=0)")
    summary, records = evaluate(rows, runner, label, confidence, stop_on)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_path or RESULTS_DIR / f"eval_set-{label}-{stamp}.json"
    labels = Path(status["labels_file"]) if status.get("labels_file") else None
    payload = {
        "label": f"eval_set_{label}",
        "timestamp_utc": stamp,
        "git_commit": _git_commit(),
        "not_the_headline": "share of items where every answer matches the people; eval 1's "
        "headline is per-question recall and precision (--dataset scorer_agreement)",
        "dataset": {"path": str(DATASET_PATH), "sha256": _sha256_file(DATASET_PATH)},
        "labels": {"path": str(labels), "sha256": _sha256_file(labels)} if labels else None,
        "status": status,
        "suite_revisions": sorted({r["suite_revision"] for r in rows}),
        "scorer_versions": sorted({r["scorer_version"] for r in rows}),
        "rubric_versions": sorted({r["rubric_version"] for r in rows}),
        "models": sorted({r["base_model"] for r in rows}),
        "runtimes": sorted({r["runtime"] for r in rows}),
        "errors": sum(1 for r in records if r["error"]),
        **(header or {}),
        "summary": summary,
        "agreement_by_answer": _agreement_by_answer(records, confidence),
        "records": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload, path


def report_eval_set(
    payload: dict[str, Any],
    label: str,
) -> None:
    """Print an eval set run: the single score, then agreement per answer."""
    _report(payload["summary"], f"{label} on the eval set (not the headline)")
    print("\n  agreement with the people, per answer (items are not independent):")
    for key, text in payload["agreement_by_answer"].items():
        print(f"    {key:32s} {text}")
    if payload["errors"]:
        print(f"\n  {payload['errors']} item(s) raised and count as wrong; see `records`")


def nothing_labelled_message(
    status: dict[str, Any],
) -> str:
    """Say why an eval set run has nothing to score."""
    return (
        f"no rate (n=0): {status['labelled']} of {status['items']} eval set items are "
        f"labelled ({len(status['awaiting_labels'])} await an episode and two people's "
        "labels; see evals/dataset/README.md). No results file is written."
    )


def run_label_dataset(
    dataset: str,
    seed: int | None,
    allow_unsettled: bool,
    out_path: Path | None,
) -> tuple[dict[str, Any], str, Path]:
    """Run eval 1 or eval 3 on its human-labelled dataset file and write the results.

    Args:
        dataset: "scorer_agreement" or "findings".
        seed: Seeds eval 3's bootstrap. Required for "findings", unused for eval 1.
        allow_unsettled: Leave out items two labelers split on and list them, instead of raising.
        out_path: Where to write, or None for evals/results/<dataset>-<stamp>.json.

    Returns:
        The results, the printable report and the path written.

    Raises:
        FileNotFoundError: If the dataset file does not exist (labels not locked).
        ValueError: If the file is malformed, items are unsettled, or the seed is missing.
    """
    # Imported here: evals._labels imports this module, so a top-level import would loop.
    from evals import findings, scorer_agreement

    file = DATASET_DIR / f"{dataset}.jsonl"
    if not file.exists():
        raise FileNotFoundError(file)
    if dataset == "findings":
        if seed is None:
            raise ValueError("--seed is required for --dataset findings (it seeds the bootstrap)")
        result = findings.evaluate_findings(file, seed=seed, allow_unsettled=allow_unsettled)
        text = findings.report_text(result)
    else:
        result = scorer_agreement.evaluate_scorer_agreement(file, allow_unsettled=allow_unsettled)
        text = scorer_agreement.report_text(result)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = _results_path(out_path, dataset, stamp)
    payload = {"label": dataset, "timestamp_utc": stamp, "git_commit": _git_commit(), **result}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload, text, path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an eval against TuneCheck (default: the pipeline check on fakes).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    # the pipeline check on scripted fakes (not a result)
    uv run python -m evals.harness

    # eval 2 on the calibration candidates; k and m are always stated
    uv run python -m evals.harness --dataset candidates_calibration --k 2 --m 3

    # eval 2 on a pilot's rows file; results go beside it
    uv run python -m evals.harness --rows evals/results/eval2-pilot-<date>/rows.jsonl --k 2 --m 3

    # the course eval set: the code scorer against people, one item per case and variant
    uv run python -m evals.harness --dataset eval_set

    # eval 1 (scorer agreement) and eval 3 (auditor correctness, seeded bootstrap)
    uv run python -m evals.harness --dataset scorer_agreement
    uv run python -m evals.harness --dataset findings --seed 1
""",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--dataset",
        choices=["pipeline", EVAL_SET_DATASET, *CANDIDATE_DATASETS, *LABEL_DATASETS],
        help="Which dataset to run (default: pipeline)",
    )
    source.add_argument(
        "--rows",
        type=Path,
        help="Eval 2 on this rows file instead of a --dataset (a pilot's, outside evals/dataset)",
    )
    parser.add_argument("--k", type=int, help="Lost cases that flag a candidate (required)")
    parser.add_argument(
        "--m", type=int, help="Verification lost cases that label regressed (required)"
    )
    parser.add_argument("--limit", type=int, help="Only run the first N rows")
    parser.add_argument("--seed", type=int, help="Seeds eval 3's bootstrap (required for findings)")
    parser.add_argument(
        "--allow-unsettled",
        action="store_true",
        help="Eval set, eval 1 and 3: leave out items two labelers split on, and list them",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        choices=sorted(Z_SCORES),
        help=f"Confidence level (default: {DEFAULT_CONFIDENCE})",
    )
    parser.add_argument("--out", type=Path, help="Write results here instead of an auto-named file")
    parser.add_argument("--debug", action="store_true", help="Set the log level to DEBUG")
    return parser


def _main_label_dataset(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> int:
    """Run eval 1 or eval 3 from the command line and print its report."""
    if args.k is not None or args.m is not None or args.limit is not None:
        parser.error(f"--k, --m and --limit are eval 2 options; {args.dataset} takes none of them")
    if args.seed is not None and args.dataset != "findings":
        parser.error("--seed seeds eval 3's bootstrap; scorer_agreement has no random step")
    try:
        _, text, path = run_label_dataset(args.dataset, args.seed, args.allow_unsettled, args.out)
    except FileNotFoundError:
        print(
            f"{DATASET_DIR / (args.dataset + '.jsonl')} does not exist: the labels are not "
            "locked yet, so the file is not committed.",
            file=sys.stderr,
        )
        return 1
    except ValueError as exc:
        parser.exit(1, f"error: {exc}\n")
    print(text)
    logger.info(f"wrote {path}")
    return 0


def _main_eval_set(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> int:
    """Run the code scorer over the eval set's labelled items and print the result."""
    from evals.eval_set import load_labelled

    if args.k is not None or args.m is not None or args.seed is not None:
        parser.error("--k, --m and --seed do not apply to --dataset eval_set")
    try:
        rows, status = load_labelled(
            DATASET_PATH, LABELS_PATH, allow_unsettled=args.allow_unsettled
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    rows = rows[: args.limit] if args.limit is not None else rows
    if not rows:
        print(nothing_labelled_message(status), file=sys.stderr)
        return 1
    payload, path = score_eval_set(rows, status, run_one, "scorer", args.confidence, args.out)
    report_eval_set(payload, "scorer")
    logger.info(f"wrote {path}")
    return 0


def main(
    argv: list[str] | None = None,
) -> int:
    """Parse arguments, run the chosen dataset, report and save.

    Args:
        argv: Arguments, or None for sys.argv.

    Returns:
        The exit code: 0 on success, 1 if a dataset file is missing or refused.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    args.dataset = ROWS_DATASET if args.rows is not None else (args.dataset or "pipeline")
    if args.dataset in LABEL_DATASETS:
        return _main_label_dataset(parser, args)
    if args.dataset == EVAL_SET_DATASET:
        return _main_eval_set(parser, args)
    if args.seed is not None or args.allow_unsettled:
        parser.error("--seed and --allow-unsettled apply to eval 1 and 3, not to an eval 2 run")
    if args.dataset == "pipeline" and (args.k is not None or args.m is not None):
        parser.error(
            f"the pipeline check fixes k={PIPELINE_K} and m={PIPELINE_M}; do not pass --k or --m"
        )
    if args.dataset != "pipeline" and (args.k is None or args.m is None):
        parser.error(
            "--k and --m are required for a candidates dataset or --rows; "
            "no default is chosen for a reported number"
        )
    try:
        rows_path = check_rows_file(args.rows) if args.rows is not None else None
        payload, path = run_dataset(
            args.dataset, args.k, args.m, args.limit, args.confidence, args.out, rows_path
        )
    except FileNotFoundError:
        print(
            f"{DATASET_DIR / (args.dataset + '.jsonl')} does not exist: the labels are not "
            "locked yet, so the file is not committed.",
            file=sys.stderr,
        )
        return 1
    except ValueError as exc:
        parser.exit(1, f"error: {exc}\n")
    if payload["pipeline_check"]:
        print(f"PIPELINE CHECK ON SCRIPTED FAKES, NOT A RESULT.\n{payload['not_a_result']}\n")
    print(render_report(payload))
    pooled = payload["pooled_row_agreement"]
    text = format_rate(pooled["successes"], pooled["n"], args.confidence)
    print(f"\npooled row agreement, not the headline (rows, not candidates): {text}")
    logger.info(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
