"""Repeat live runs of the training agent on two fake job states, keeping every run (#223).

Issue #223 asks for at least 3 independent runs per job state at the current
TRAINING_AGENT_VERSION, with every run kept. This script makes the same two job states as
PR #221 (one failed with a planted CUDA error, one done) with FakeTrainer, then runs the
training agent on each state `--repeats` times against the agents' model. Each run gets a
fresh client and a fresh conversation; nothing carries over between runs.

Every run is written to its own file, whatever happens: a note that stopped early is kept,
and a run that raised is kept with its error. index.json lists every run in order. The
script exits 0 only if every run submitted a note.

Run it from the folder that should hold the job states (paths in the notes stay relative):

    uv run python src/tunecheck/training/validation/run_training_agent_repeats.py \
        --work-dir live --out-dir runs --repeats 3 \
        --max-attempts 2 --max-steps 8 --max-tokens 30000
"""

import argparse
import json
import logging
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tunecheck.training.job import FakeTrainer, JobSpec, run_training_job
from tunecheck.training.training_agent import (
    AGENT,
    DEFAULT_MAX_OUTPUT_TOKENS,
    TRAINING_AGENT_VERSION,
    load_job_state,
    run_training_agent,
)

logger = logging.getLogger(__name__)

# The same job inputs as PR #221, so the runs can be compared with its two.
BASE_MODEL: str = "Qwen/Qwen3-8B"
BASE_REVISION: str = "b968826d9c46dd6066d109eabc6255188de91218"
TOTAL_STEPS: int = 6
CHECKPOINT_EVERY: int = 2
FAIL_AT_STEP_INDEX: int = 3
PLANTED_ERROR: str = "CUDA error: an illegal memory access was encountered"
JOB_STATES: tuple[str, ...] = ("fail", "done")


def _commit() -> str | None:
    """The commit this script was checked out at, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _make_job(
    work_dir: Path,
    kind: str,
    max_attempts: int,
) -> Path:
    """Run one fake attempt for job state `kind` and return its folder.

    Raises:
        FileExistsError: If the folder already exists, so old states are never reused.
    """
    job_dir = work_dir / kind
    if job_dir.exists():
        raise FileExistsError(f"{job_dir} exists; use a new --work-dir")
    spec = JobSpec(
        job_id=f"live-{kind}",
        base_model=BASE_MODEL,
        base_revision=BASE_REVISION,
        dataset_digest="sha256:live",
        recipe="qlora_checked_v2",
        seed=0,
        total_steps=TOTAL_STEPS,
    )
    fail_at = {FAIL_AT_STEP_INDEX: RuntimeError(PLANTED_ERROR)} if kind == "fail" else None
    trainer = FakeTrainer(fail_at=fail_at)
    run_training_job(spec, trainer, job_dir, CHECKPOINT_EVERY, max_attempts)
    return job_dir


def _one_run(
    job_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run the agent once on a job folder. An exception is recorded, not raised."""
    # Imported here so a missing model setting fails this run's record, not the script.
    from tunecheck.agent_model import chat_client_from_env

    state = load_job_state(job_dir)
    started = time.perf_counter()
    record: dict[str, Any] = {"job_state": state, "note": None, "error": None}
    try:
        client = chat_client_from_env(AGENT, default_max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS)
        note = run_training_agent(state, args.max_attempts, client, args.max_steps, args.max_tokens)
        record["note"] = note.to_json()
    except Exception as error:  # noqa: BLE001 - every failure is kept as a record
        record["error"] = f"{type(error).__name__}: {error}"
    record["seconds"] = round(time.perf_counter() - started, 3)
    return record


def _index_row(
    name: str,
    kind: str,
    repeat: int,
    record: dict[str, Any],
) -> dict[str, Any]:
    """The index line for one run."""
    note = record["note"] or {}
    return {
        "file": name,
        "job_state": kind,
        "repeat": repeat,
        "started_at": record["started_at"],
        "seconds": record["seconds"],
        "error": record["error"],
        "stop_reason": note.get("stop_reason"),
        "steps": note.get("steps"),
        "tool_calls": [a["name"] for a in note.get("attempts", [])],
        "tool_errors": sum(1 for a in note.get("attempts", []) if a.get("error")),
        "input_tokens": note.get("input_tokens"),
        "output_tokens": note.get("output_tokens"),
        "agent_model": note.get("agent_model"),
        "agent_version": note.get("agent_version"),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    parser.add_argument("--max-attempts", type=int, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    """Make both job states, run the agent on each --repeats times, write every run."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    jobs = {kind: _make_job(args.work_dir, kind, args.max_attempts) for kind in JOB_STATES}
    rows = []
    for repeat in range(1, args.repeats + 1):
        for kind, job_dir in jobs.items():
            started_at = datetime.now(UTC).isoformat(timespec="seconds")
            record = {"started_at": started_at, **_one_run(job_dir, args)}
            name = f"training-agent-note-{kind}-{repeat}.json"
            (args.out_dir / name).write_text(json.dumps(record, indent=2), encoding="utf-8")
            rows.append(_index_row(name, kind, repeat, record))
            logger.info(f"{name}: {rows[-1]['stop_reason'] or rows[-1]['error']}")
    index = {
        "commit": _commit(),
        "training_agent_version": TRAINING_AGENT_VERSION,
        "caps": {k: getattr(args, k) for k in ("max_attempts", "max_steps", "max_tokens")},
        "runs": rows,
    }
    (args.out_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    submitted = sum(1 for row in rows if row["stop_reason"] == "submitted")
    logger.info(f"{submitted} of {len(rows)} runs submitted a note; wrote {args.out_dir}")
    raise SystemExit(0 if submitted == len(rows) else 3)


if __name__ == "__main__":
    main()
