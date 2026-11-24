"""Run an eval against TuneCheck and report scores with confidence intervals.

Run it:
    uv run python -m evals.harness                       # the pipeline check (default)
    uv run python -m evals.harness --dataset candidates_calibration --k 2 --m 3
    uv run python -m evals.harness --dataset pipeline --limit 2 --out /tmp/pipeline.json

Eval 2 (detection and false alarms, the headline) lives in evals/detection.py and
runs here, one run per `--dataset` (evals/DESIGN.md, "How it lands in the course
harness"). `scorer_agreement` (eval 1, evals/scorer_agreement.py) and `findings`
(eval 3, evals/findings.py) run here too, from their locked dataset files. The
template's `load_dataset`, `run_one` and `evaluate` stay for
evals/baseline.py and the course's eval-set shape.

The default run is the pipeline check on scripted fakes. It never reads
`candidates_final.jsonl`, whose labels stay locked until the final numbers are
recorded, and its results go to `evals/results/pipeline/`, out of the score history.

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

from evals.detection import load_candidates, render_report, run_eval2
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
PIPELINE_DIR_NAME = "pipeline"
CANDIDATE_DATASETS: tuple[str, ...] = ("candidates_calibration", "candidates_final")
LABEL_DATASETS: tuple[str, ...] = ("scorer_agreement", "findings")


def _wilson_interval(
    successes: int,
    n: int,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (see evals.stats.wilson_interval).

    Kept under this name because other evals import it.

    Args:
        successes: Number of successes.
        n: Number of trials.
        confidence: Confidence level. One of the keys of Z_SCORES.

    Returns:
        The (low, high) bounds as proportions. Returns (0.0, 0.0) when n is 0,
        as the course template did; evals.stats.wilson_interval returns None
        there, and new code should use that.

    Raises:
        ValueError: If confidence is not one of the keys of Z_SCORES (raised by
            evals.stats.wilson_interval, so both functions refuse the same values).

    Example:
        >>> low, high = _wilson_interval(137, 200)
        >>> round(low, 3), round(high, 3)
        (0.618, 0.745)
    """
    return wilson_interval(successes, n, confidence) or (0.0, 0.0)


def _summarize(
    records: list[dict],
    confidence: float,
) -> dict:
    """Aggregate per-example records into the numbers you put in the paper.

    Args:
        records: One dict per example, each with a boolean "correct" key and a
            float "latency_s" key.
        confidence: Confidence level for the interval.

    Returns:
        A summary dict with n, the score, the interval, and latency percentiles.
    """
    n = len(records)
    successes = sum(1 for r in records if r.get("correct"))
    low, high = _wilson_interval(successes, n, confidence)

    latencies = sorted(r.get("latency_s", 0.0) for r in records)

    def pct(q: float) -> float:
        if not latencies:
            return 0.0
        return latencies[min(len(latencies) - 1, int(q * len(latencies)))]

    return {
        "n": n,
        "successes": successes,
        "score": successes / n if n else 0.0,
        "confidence": confidence,
        "ci_low": low,
        "ci_high": high,
        "latency_p50_s": pct(0.50),
        "latency_p95_s": pct(0.95),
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
    print(f"  score      : {summary['score']:.3f} (n={summary['n']})")
    print(
        f"  {int(summary['confidence'] * 100)}% CI    : "
        f"{summary['ci_low']:.3f} to {summary['ci_high']:.3f}"
    )
    print(
        f"  latency    : p50 {summary['latency_p50_s']:.2f}s, p95 {summary['latency_p95_s']:.2f}s"
    )
    print(
        f"\n  for the paper: {summary['score'] * 100:.1f}% "
        f"(n={summary['n']}, {int(summary['confidence'] * 100)}% CI "
        f"{summary['ci_low'] * 100:.1f}-{summary['ci_high'] * 100:.1f})"
    )


def load_dataset(
    path: Path = DATASET_PATH,
    limit: int | None = None,
) -> list[dict]:
    """Load the eval set.

    TODO: this is yours. One JSON object per line. The only keys this harness
    needs are an input and whatever your scorer compares against, so a minimal
    row looks like:

        {"id": "001", "input": "...", "expected": "..."}

    Add whatever else your project needs. Document the provenance of every
    field in evals/dataset/README.md, because "who made these labels" is a
    graded question.

    Args:
        path: Path to the JSONL eval set.
        limit: Stop after this many rows, for a fast loop while developing.

    Returns:
        The rows, in file order.

    Raises:
        FileNotFoundError: If the eval set does not exist yet.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No eval set at {path}. Create it before you build the system, not after. "
            f"See EVALUATION.md."
        )

    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break

    logger.info(f"loaded {len(rows)} eval examples from {path}")
    return rows


def run_one(
    row: dict,
) -> tuple[Any, bool]:
    """Run your system on one example and say whether it was right.

    TODO: this is yours, and it is the only place your system is called.

    Return the output and a boolean. How you decide the boolean is a design
    decision you have to defend: exact match, a rubric, a judge from
    evals/judge.py. Whatever you choose, EVALUATION.md asks you to be able to
    say what the metric shows when your system fails.

    Args:
        row: One row from load_dataset.

    Returns:
        A tuple of (output, correct).
    """
    raise NotImplementedError(
        "Implement run_one: call your system on row['input'] and score the result"
    )


def evaluate(
    rows: list[dict],
    runner: Callable[[dict], tuple[Any, bool]] = run_one,
    label: str = "system",
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[dict, list[dict]]:
    """Run every example through a runner and collect per-example records.

    Shared by the harness and the baseline, so both are scored identically. That
    is the point of a baseline: same set, same scorer, different system.

    Args:
        rows: Eval examples.
        runner: Callable taking a row and returning (output, correct).
        label: What is being evaluated, for logging.
        confidence: Confidence level for the interval.

    Returns:
        A tuple of (summary, records).
    """
    records: list[dict] = []

    for index, row in enumerate(rows, start=1):
        started = time.time()
        try:
            output, correct = runner(row)
            error = None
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
                "latency_s": round(time.time() - started, 3),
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
    """Where a run's file goes. A pipeline check may never land in evals/results itself."""
    if dataset == "pipeline":
        path = out_path or RESULTS_DIR / PIPELINE_DIR_NAME / f"{stamp}.json"
        if path.resolve().parent == RESULTS_DIR.resolve():
            raise ValueError(
                f"a pipeline check is out of the score history: write it under "
                f"{RESULTS_DIR / PIPELINE_DIR_NAME}, not {RESULTS_DIR}"
            )
        return path
    return out_path or RESULTS_DIR / f"{dataset}-{stamp}.json"


def run_dataset(
    dataset: str,
    k: int | None,
    m: int | None,
    limit: int | None,
    confidence: float,
    out_path: Path | None,
) -> tuple[dict[str, Any], Path]:
    """Run eval 2 on the pipeline fakes or on a candidates file, and write the results.

    Args:
        dataset: "pipeline", "candidates_calibration" or "candidates_final".
        k: Lost cases that flag a candidate. Fixed for the pipeline check.
        m: Verification lost cases that make a candidate regressed. Fixed for the pipeline check.
        limit: Only use the first rows.
        confidence: Interval confidence level.
        out_path: Where to write, or None for the default place.

    Returns:
        The results payload and the path it was written to.

    Raises:
        FileNotFoundError: If a candidates file does not exist.
        ValueError: If a row, comparison or output path is refused.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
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
            file = DATASET_DIR / f"{dataset}.jsonl"
            base_dir, rows = file.parent, load_candidates(file)
            header["dataset"] = {"name": dataset, "path": str(file), "sha256": _sha256_file(file)}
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

    # eval 1 (scorer agreement) and eval 3 (auditor correctness, seeded bootstrap)
    uv run python -m evals.harness --dataset scorer_agreement
    uv run python -m evals.harness --dataset findings --seed 1
""",
    )
    parser.add_argument(
        "--dataset",
        default="pipeline",
        choices=["pipeline", *CANDIDATE_DATASETS, *LABEL_DATASETS],
        help="Which dataset to run (default: pipeline)",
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
        help="Eval 1 and 3: leave out items two labelers split on, and list them",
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
    if args.dataset in LABEL_DATASETS:
        return _main_label_dataset(parser, args)
    if args.dataset == "pipeline" and (args.k is not None or args.m is not None):
        parser.error(
            f"the pipeline check fixes k={PIPELINE_K} and m={PIPELINE_M}; do not pass --k or --m"
        )
    if args.dataset != "pipeline" and (args.k is None or args.m is None):
        parser.error(
            "--k and --m are required for a candidates dataset; "
            "no default is chosen for a reported number"
        )
    try:
        payload, path = run_dataset(
            args.dataset, args.k, args.m, args.limit, args.confidence, args.out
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
