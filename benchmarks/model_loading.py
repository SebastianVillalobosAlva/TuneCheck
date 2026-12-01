"""Time how long a model server takes to load, from launch to its first good /v1/models.

A run cannot see this: vLLM loads the base model and adapter before any run
starts, so each run's setup_and_model_loading_s stays None. benchmarks/README.md
measures it once per server start instead, cold and warm. This launches the
server command, polls <base-url>/models until it answers 200 with at least one
model, and records the seconds:

    uv run python -m benchmarks.model_loading --state cold \\
        --base-url http://localhost:8000/v1 --label "Qwen3-8B bf16 + adapter" \\
        --hardware "Jetstream2 g3.large" -- /path/to/vllm-env/bin/vllm serve ...

- Nothing may answer at --base-url before the launch: a server still up (or
  still shutting down) would answer instead and give a near-zero time, so the
  script refuses to start and records nothing.
- --state is what the person knows about the page cache: "cold" (first start
  after a reboot, or after dropping the cache) or "warm" (started again right
  after a stop). The script cannot tell, so it records what it is told.
- The server runs in its own process group and keeps running after it is ready
  (closing this script leaves it up for the batch), unless --stop. Stopping
  signals the whole group, since vLLM runs its engine in child processes: SIGTERM,
  then SIGKILL after --grace-s. To stop it later: kill -- -<pid> (printed). Its
  output goes to --log.
- If the server exits first, is not ready within --timeout-s, or the wait ends
  any other way (Ctrl-C, an error), the script stops it; nothing is recorded.
- The time is taken when a check succeeds, so it is accurate to about --poll-s,
  which is saved with it.
- Each measurement is appended as one JSON line to --out
  (benchmarks/results/model_loading.jsonl); earlier lines are never changed.
"""

import argparse
import json
import logging
import math
import os
import shlex
import signal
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
    hardware: str
    state: str
    seconds_to_ready: float
    poll_s: float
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
        body = response.json()
    except ValueError:
        return None
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        return None
    ids = [item.get("id") for item in data if isinstance(item, dict) and item.get("id")]
    return ids or None


def _answers(
    client: httpx.Client,
    base_url: str,
) -> bool:
    """True if anything at all answers at base_url/models."""
    try:
        client.get(f"{base_url}/models")
    except httpx.TransportError:
        return False
    return True


def stop_server(
    process: subprocess.Popen,
    grace_s: float = 60.0,
) -> None:
    """Stop the server's whole process group: SIGTERM, then SIGKILL after grace_s.

    The grace period covers the whole group, not only the launcher: vLLM's
    engine runs in a child that can still be shutting down after the launcher
    exits, so the group gets SIGKILL only if any member outlives grace_s.
    """
    if process.poll() is not None and not _group_alive(process.pid):
        return
    _signal_group(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        process.poll()  # Reaps the launcher once it exits, so it stops counting as alive.
        if not _group_alive(process.pid):
            return
        time.sleep(0.05)
    _signal_group(process.pid, signal.SIGKILL)
    process.wait()


def _signal_group(
    pgid: int,
    sig: signal.Signals,
) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass  # The group is gone already, or only zombies are left (see _group_alive).


def _group_alive(
    pgid: int,
) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # macOS answers EPERM when only zombies are left (exited, not yet reaped
        # by init): nothing is running. The group is our own child's, never another
        # user's, so EPERM cannot mean a live process we may not signal.
        return False
    return True


def time_to_ready(
    command: list[str],
    base_url: str,
    log: Path,
    timeout_s: float = 1800.0,
    poll_s: float = 1.0,
    stop: bool = False,
    grace_s: float = 60.0,
) -> tuple[float, list[str], subprocess.Popen]:
    """Launch command and time it until base_url/models lists a model.

    Args:
        command: The server command, such as ["vllm", "serve", ...].
        base_url: The server's OpenAI-compatible base, such as http://localhost:8000/v1.
        log: Where the server's output goes.
        timeout_s: Most seconds to wait.
        poll_s: Seconds between checks.
        stop: Stop the server once it is ready.
        grace_s: Seconds between SIGTERM and SIGKILL when stopping it.

    Returns:
        The seconds from launch to ready, the model ids listed, and the process.

    Raises:
        ValueError: If a limit is out of range, the command is empty, or
            something already answers at base_url (nothing is launched then).
        RuntimeError: If the server exits first, or is not ready in time; it
            is stopped either way, as on any other way out of the wait.
    """
    if not command:
        raise ValueError("give the server command after --")
    limits = {"timeout_s": timeout_s, "poll_s": poll_s, "grace_s": grace_s}
    if not all(math.isfinite(value) for value in limits.values()):
        raise ValueError(f"timer limits must be finite numbers, got {limits}")
    if not timeout_s > 0 or not poll_s > 0 or not grace_s >= 0:
        raise ValueError("timeout_s and poll_s must be above 0, grace_s at least 0")
    base_url = base_url.rstrip("/")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as out, httpx.Client(timeout=5) as client:
        if _answers(client, base_url):
            raise ValueError(
                f"something already answers at {base_url}; stop it first (an old server "
                "would be timed instead of the new one)"
            )
        started = time.perf_counter()
        process = subprocess.Popen(
            command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            seconds, models = _wait(process, client, base_url, started, timeout_s, poll_s, log)
        except BaseException:  # Timeout, exit, Ctrl-C or an error: never leave it running.
            stop_server(process, grace_s)
            raise
        if stop:
            stop_server(process, grace_s)
        return seconds, models, process


def _wait(
    process: subprocess.Popen,
    client: httpx.Client,
    base_url: str,
    started: float,
    timeout_s: float,
    poll_s: float,
    log: Path,
) -> tuple[float, list[str]]:
    """Poll until the server lists a model; the time is taken when the check succeeds."""
    while time.perf_counter() - started < timeout_s:
        if process.poll() is not None:
            raise RuntimeError(
                f"the server exited with code {process.returncode} before it was ready, "
                f"after {time.perf_counter() - started:.1f} s; see {log}"
            )
        models = _ready_models(client, base_url)
        if models is not None:
            return time.perf_counter() - started, models
        time.sleep(poll_s)
    raise RuntimeError(f"the server was not ready within {timeout_s:g} s; see {log}")


def _record(
    path: Path,
    loading: Loading,
) -> None:
    """Append one JSON line; earlier measurements stay as they are."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A line cut off by a crash must not swallow this one.
    starts_clean = not path.exists() or path.read_bytes()[-1:] in (b"", b"\n")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(("" if starts_clean else "\n") + json.dumps(asdict(loading)) + "\n")


def table_row(
    loading: Loading,
) -> str:
    """The row for the README's setup table (n=1 per measurement)."""
    server = Path(shlex.split(loading.command)[0]).name
    return (
        f"| {server} | {loading.label} | {loading.hardware} | {loading.state} | "
        f"{loading.seconds_to_ready:.1f} | 1 | {loading.date} |"
    )


def _parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Time a model server from launch to ready")
    parser.add_argument("--state", required=True, choices=STATES, help="Page cache: cold or warm")
    parser.add_argument("--base-url", required=True, help="Such as http://localhost:8000/v1")
    parser.add_argument("--label", required=True, help="Model and precision")
    parser.add_argument("--hardware", required=True, help="Instance or GPU")
    parser.add_argument("--grace-s", type=float, default=60.0, help="SIGTERM to SIGKILL")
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
            args.command,
            args.base_url,
            args.log,
            args.timeout_s,
            args.poll_s,
            args.stop,
            args.grace_s,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"not measured: {exc}") from None
    loading = Loading(
        label=args.label,
        hardware=args.hardware,
        state=args.state,
        seconds_to_ready=round(seconds, 3),
        poll_s=args.poll_s,
        models=models,
        command=shlex.join(args.command),
        date=datetime.now(UTC).date().isoformat(),
    )
    _record(args.out, loading)
    print(table_row(loading))
    if not args.stop:
        print(f"server still running (group {process.pid}); stop it with: kill -- -{process.pid}")


if __name__ == "__main__":
    main()
