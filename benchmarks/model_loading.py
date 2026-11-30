"""Time how long a model server takes to load, from launch to its first good /v1/models.

A run cannot see this: vLLM loads the base model and adapter before any run
starts, so each run's setup_and_model_loading_s stays None. benchmarks/README.md
measures it once per server start instead, cold and warm. This launches the
server command, polls <base-url>/models until it answers 200 with at least one
model, and records the seconds:

    uv run python -m benchmarks.model_loading --state cold \\
        --base-url http://localhost:8000/v1 --label "Qwen3-8B bf16 + adapter, g3.large" \\
        -- vllm serve Qwen/Qwen3-8B --revision <40 hex> --enable-lora ...

- --state is what the person knows about the page cache: "cold" (first start
  after a reboot, or after dropping the cache) or "warm" (started again right
  after a stop). The script cannot tell, so it records what it is told.
- The server keeps running after it is ready (in its own session, so closing
  this script leaves it up for the batch), unless --stop. Its output goes to
  --log.
- If the server exits first, or is not ready within --timeout-s, the script
  stops it and fails; nothing is recorded.
- Each measurement is appended as one JSON line to --out
  (benchmarks/results/model_loading.jsonl); earlier lines are never changed.
"""

import argparse
import json
import logging
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

RESULTS = Path(__file__).resolve().parent / "results" / "model_loading.jsonl"
STATES = ("cold", "warm")


@dataclass(frozen=True)
class Loading:
    """One measured server start."""

    label: str
    state: str
    seconds_to_ready: float
    models: list[str]
    command: str
    date: str


def _ready_models(
    client: httpx.Client,
    base_url: str,
) -> list[str] | None:
    """The model ids the server lists, or None if it is not ready yet."""
    try:
        response = client.get(f"{base_url}/models")
    except httpx.TransportError:
        return None
    if response.status_code != 200:
        return None
    try:
        data = response.json().get("data") or []
    except ValueError:
        return None
    ids = [item.get("id") for item in data if isinstance(item, dict) and item.get("id")]
    return ids or None


def _stop(
    process: subprocess.Popen,
) -> None:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def time_to_ready(
    command: list[str],
    base_url: str,
    log: Path,
    timeout_s: float = 1800.0,
    poll_s: float = 1.0,
    stop: bool = False,
) -> tuple[float, list[str], subprocess.Popen]:
    """Launch command and time it until base_url/models lists a model.

    Args:
        command: The server command, such as ["vllm", "serve", ...].
        base_url: The server's OpenAI-compatible base, such as http://localhost:8000/v1.
        log: Where the server's output goes.
        timeout_s: Most seconds to wait.
        poll_s: Seconds between checks.
        stop: Stop the server once it is ready.

    Returns:
        The seconds from launch to ready, the model ids listed, and the process.

    Raises:
        ValueError: If a limit is out of range or the command is empty.
        RuntimeError: If the server exits first, or is not ready in time; it
            is stopped either way.
    """
    if not command:
        raise ValueError("give the server command after --")
    if not timeout_s > 0 or not poll_s > 0:
        raise ValueError("timeout_s and poll_s must be above 0")
    base_url = base_url.rstrip("/")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as out, httpx.Client(timeout=5) as client:
        started = time.perf_counter()
        process = subprocess.Popen(
            command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        while (elapsed := time.perf_counter() - started) < timeout_s:
            if process.poll() is not None:
                raise RuntimeError(
                    f"the server exited with code {process.returncode} before it was "
                    f"ready, after {elapsed:.1f} s; see {log}"
                )
            models = _ready_models(client, base_url)
            if models is not None:
                if stop:
                    _stop(process)
                return elapsed, models, process
            time.sleep(poll_s)
        _stop(process)
        raise RuntimeError(f"the server was not ready within {timeout_s:g} s; see {log}")


def _record(
    path: Path,
    loading: Loading,
) -> None:
    """Append one JSON line; earlier measurements stay as they are."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(loading)) + "\n")


def table_row(
    loading: Loading,
) -> str:
    """The row for the README's setup table (n=1 per measurement)."""
    return (
        f"| {loading.command.split()[0]} | {loading.label} | | {loading.state} | "
        f"{loading.seconds_to_ready:.1f} | 1 | {loading.date} |"
    )


def _parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Time a model server from launch to ready")
    parser.add_argument("--state", required=True, choices=STATES, help="Page cache: cold or warm")
    parser.add_argument("--base-url", required=True, help="Such as http://localhost:8000/v1")
    parser.add_argument("--label", required=True, help="Model, precision and hardware")
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument("--poll-s", type=float, default=1.0)
    parser.add_argument("--log", type=Path, default=Path("runs/model_loading/server.log"))
    parser.add_argument("--out", type=Path, default=RESULTS, help="JSON lines, appended")
    parser.add_argument("--stop", action="store_true", help="Stop the server once ready")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- then the server command")
    args = parser.parse_args(argv)
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    return args


def main(
    argv: list[str] | None = None,
) -> None:
    """Launch, time, record, and print the README row."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args(argv)
    try:
        seconds, models, process = time_to_ready(
            args.command, args.base_url, args.log, args.timeout_s, args.poll_s, args.stop
        )
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"not measured: {exc}") from None
    loading = Loading(
        label=args.label,
        state=args.state,
        seconds_to_ready=round(seconds, 3),
        models=models,
        command=shlex.join(args.command),
        date=datetime.now(UTC).date().isoformat(),
    )
    _record(args.out, loading)
    print(table_row(loading))
    if not args.stop:
        print(f"server still running (pid {process.pid}); stop it with: kill {process.pid}")


if __name__ == "__main__":
    main()
