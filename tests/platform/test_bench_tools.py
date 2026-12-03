"""The benchmark tools: the batch runner and the model-loading timer.

Each rule from both sides: a batch that reaches its reports is summarized, and one
that stops (a person needed, a run that failed or raised, the spend cap) says where
and why and saves no results file; a server that comes up is timed and recorded,
and one that dies, never answers, or finds the port taken records nothing.
"""

import json
import os
import signal
import socket
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from benchmarks import model_loading, run_batch
from benchmarks.model_loading import stop_server, time_to_ready
from benchmarks.run_batch import BatchLimits
from benchmarks.run_batch import run_batch as start_batch
from tests.platform.test_served_run import _served_run_file
from tests.platform.test_served_run import adapter_dir as adapter_dir  # noqa: F401 (fixture)
from tunecheck import main as cli
from tunecheck.platform.database import MODEL_REVISIONS, RunDatabase, Usage
from tunecheck.platform.handlers import CONFIG_KEY, Step, stub_handlers
from tunecheck.platform.integration import FAKE_CONFIG
from tunecheck.platform.states import State

TASK = "audit the support adapter"


def _limits(count: int = 3, **changes: Any) -> BatchLimits:
    return BatchLimits(**({"count": count, "max_batch_usd": 5.0} | changes))


# The batch runner


def test_a_fake_batch_runs_every_run_and_is_summarized_as_fake(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "fake.json"
    argv = ["--fake-run", "--task", TASK, "--count", "3", "--runs-dir", str(tmp_path / "b")]
    run_batch.main([*argv, "--label", "fakes", "--max-batch-usd", "1", "--out", str(out)])
    printed = capsys.readouterr().out
    assert "FAKE" in printed and "(n=3)" in printed and "STOPPED" not in printed
    saved = json.loads(out.read_text())
    assert saved["reports"] == 3 and saved["fake"] is True and saved["concurrency"] == 1
    assert len(list((tmp_path / "b").glob("*/cost_and_latency.json"))) == 3


def test_a_fake_batch_may_not_be_saved_among_the_results(tmp_path: Path) -> None:
    out = run_batch.RESULTS_DIR / "never-written.json"
    argv = ["--fake-run", "--task", TASK, "--count", "1", "--runs-dir", str(tmp_path / "b")]
    with pytest.raises(SystemExit):
        run_batch.main([*argv, "--label", "x", "--max-batch-usd", "1", "--out", str(out)])
    assert not out.exists() and not (tmp_path / "b").exists()


def test_a_folder_that_exists_is_refused_before_any_run(tmp_path: Path) -> None:
    (tmp_path / "b").mkdir()
    with pytest.raises(FileExistsError):
        start_batch(TASK, _limits(2), tmp_path / "b")
    assert list((tmp_path / "b").iterdir()) == []


@pytest.mark.parametrize(
    "changes",
    [
        {"count": 0},
        {"count": -1},
        {"count": 2.0},
        {"count": True},
        {"max_batch_usd": 0},
        {"max_batch_usd": float("inf")},
        {"max_batch_usd": True},
    ],
)
def test_a_limit_out_of_range_is_refused(tmp_path: Path, changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        start_batch(TASK, _limits(**changes), tmp_path / "b")
    assert not (tmp_path / "b").exists()


def test_an_existing_out_file_is_refused_before_any_run(tmp_path: Path) -> None:
    out = tmp_path / "taken.json"
    out.write_text("{}")
    argv = ["--fake-run", "--task", TASK, "--count", "1", "--runs-dir", str(tmp_path / "b")]
    with pytest.raises(SystemExit):
        run_batch.main([*argv, "--label", "x", "--max-batch-usd", "1", "--out", str(out)])
    assert not (tmp_path / "b").exists()


def _served_with(monkeypatch: pytest.MonkeyPatch, handlers: dict) -> None:
    """Make --served-run use these handlers instead of reading a run file."""
    monkeypatch.setattr(run_batch, "build_handlers", lambda *args: handlers)
    monkeypatch.setattr(run_batch, "_trained", lambda served_run: False)


# A real-looking config: a pinned revision (not the fakes'), an imported adapter.
SERVED_CONFIG = FAKE_CONFIG.model_copy(
    update={"base_revision": MODEL_REVISIONS["Qwen/Qwen3-8B"], "precision": "bf16"}
)


def _to_report_ready(spend: float | None = 0.0) -> dict:
    """Stubs that skip the approval (a frozen suite, as #123 allows) and stop at REPORT_READY."""
    handlers = stub_handlers()
    config = {CONFIG_KEY: SERVED_CONFIG.model_dump(mode="json")}
    handlers[State.REQUEST] = lambda run: Step(State.CONFIGURED, "config", Usage(), config)
    report = {"report_path": "audit/report.json", "auditor_mode": "fake"}  # As served runs save.
    handlers[State.INVESTIGATE] = lambda run: Step(State.REPORT_READY, "report", Usage(), report)
    handlers[State.SUITE_CHECK] = lambda run: Step(State.SUITE_FROZEN, "frozen suite", Usage())
    usage = None if spend is None else Usage(gpu_usd=spend)
    handlers[State.AUDIT_RUN] = lambda run: Step(State.INVESTIGATE, "scored", usage)
    return handlers


def test_a_served_batch_reaches_every_report_without_any_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _served_with(monkeypatch, _to_report_ready())
    result, _ = start_batch(TASK, _limits(3), tmp_path / "b", served_run=tmp_path / "run.json")
    assert [state for _, state in result.runs] == [State.REPORT_READY] * 3
    assert result.stopped is None
    db = RunDatabase(tmp_path / "b" / run_batch.DB_NAME)
    for run_id, _ in result.runs:  # Left undecided: nobody approved or decided anything.
        assert db.waiting_states(run_id) == [State.REPORT_READY]


def test_a_run_waiting_for_a_person_stops_the_batch_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _served_with(monkeypatch, stub_handlers())  # The stubs stop at AWAITING_APPROVAL.
    result, _ = start_batch(TASK, _limits(3), tmp_path / "b", served_run=tmp_path / "run.json")
    assert [state for _, state in result.runs] == [State.AWAITING_APPROVAL]
    assert result.stopped is not None and "run 1" in result.stopped
    assert "AWAITING_APPROVAL" in result.stopped


def test_a_partial_batch_prints_a_stopped_row_and_saves_no_results_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    handlers = _to_report_ready()
    calls = []

    def preflight(run: Any) -> Step:
        calls.append(run.run_id)
        if len(calls) == 3:
            return Step(State.BLOCKED, "tool calls failed")
        return Step(State.DATA, "ok", Usage())

    handlers[State.PREFLIGHT] = preflight
    _served_with(monkeypatch, handlers)
    out = tmp_path / "out.json"
    argv = ["--served-run", str(tmp_path / "run.json"), "--task", TASK, "--count", "5"]
    argv += ["--runs-dir", str(tmp_path / "b"), "--label", "x", "--max-batch-usd", "5"]
    with pytest.raises(SystemExit, match="no results file saved"):
        run_batch.main([*argv, "--out", str(out)])
    printed = capsys.readouterr().out
    assert "STOPPED after 3 of 5 runs: run 3" in printed and "tool calls failed" in printed
    assert "STOPPED after 3 of 5 runs (not a result): |" in printed
    assert not out.exists()


def test_a_run_that_raises_stops_the_batch_with_the_reason_and_keeps_earlier_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    real = run_batch.run_request

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:
            raise OSError("connection reset")
        return real(*args, **kwargs)

    _served_with(monkeypatch, _to_report_ready())
    monkeypatch.setattr(run_batch, "run_request", flaky)
    result, _ = start_batch(TASK, _limits(4), tmp_path / "b", served_run=tmp_path / "run.json")
    assert len(result.runs) == 1
    assert result.stopped == "run 2 raised OSError: connection reset"


def test_the_batch_stops_once_known_spend_reaches_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _served_with(monkeypatch, _to_report_ready(spend=0.4))
    result, _ = start_batch(
        TASK, _limits(5, max_batch_usd=1.0), tmp_path / "b", served_run=tmp_path / "run.json"
    )
    assert len(result.runs) == 3  # 0.4, 0.8, 1.2: the fourth would start past the cap.
    assert result.known_usd == pytest.approx(1.2)
    assert result.stopped is not None and "before run 4" in result.stopped


def test_unknown_spend_is_counted_apart_and_not_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _served_with(monkeypatch, _to_report_ready(spend=None))  # No GPU rate: spend unknown.
    argv = ["--served-run", str(tmp_path / "run.json"), "--task", TASK, "--count", "2"]
    argv += ["--runs-dir", str(tmp_path / "b"), "--label", "x", "--max-batch-usd", "0.01"]
    run_batch.main(argv)
    printed = capsys.readouterr().out
    assert "STOPPED" not in printed  # The cap cannot stop what is not priced...
    assert "unknown spend (not priced, not capped): 2 of 2" in printed  # ...so it is shown.


def test_a_bad_run_file_stops_before_the_folder_is_made(tmp_path: Path) -> None:
    with pytest.raises((OSError, ValueError)):
        start_batch(TASK, _limits(1), tmp_path / "b", served_run=tmp_path / "missing.json")
    assert not (tmp_path / "b").exists()


def test_a_real_run_file_is_read_the_way_the_cli_reads_it(
    tmp_path: Path,
    adapter_dir: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    run_file = _served_run_file(tmp_path, adapter_dir)
    built = []
    real = cli.build_handlers

    def spy(*args: Any) -> Any:
        built.append(args)
        return real(*args)

    monkeypatch.setattr(run_batch, "build_handlers", spy)
    monkeypatch.setattr(
        run_batch,
        "run_request",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop before any serving")),
    )
    result, trained = start_batch(TASK, _limits(1), tmp_path / "b", served_run=run_file)
    assert built == [(run_file, False, tmp_path / "b", run_batch.MAX_TRAINING_RETRIES)]
    assert (
        trained is False and result.stopped == "run 1 raised RuntimeError: stop before any serving"
    )


# The model-loading timer


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _server_script(port: int, delay_s: float, models: list[str]) -> str:
    body = json.dumps({"data": [{"id": m} for m in models]})
    return f"""
import http.server, time
time.sleep({delay_s})
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ok = self.path == "/v1/models"
        self.send_response(200 if ok else 404)
        self.end_headers()
        if ok:
            self.wfile.write({body!r}.encode())
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", {port}), H).serve_forever()
"""


def _server(port: int, delay_s: float, models: list[str]) -> list[str]:
    """A command that waits delay_s, then serves /v1/models listing models."""
    return [sys.executable, "-c", _server_script(port, delay_s, models)]


def _parent_with_server_child(port: int) -> list[str]:
    """Like vLLM: the launched process starts the server as a child and waits on it."""
    child = _server_script(port, 0.0, ["candidate"])
    script = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    return [sys.executable, "-c", script]


def _answers(port: int) -> bool:
    try:
        httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=1)
    except httpx.TransportError:
        return False
    return True


def test_a_server_that_comes_up_is_timed_and_its_models_listed(tmp_path: Path) -> None:
    port = _free_port()
    seconds, models, process = time_to_ready(
        _server(port, 0.3, ["candidate"]),
        f"http://127.0.0.1:{port}/v1/",
        tmp_path / "server.log",
        timeout_s=20,
        poll_s=0.05,
        stop=True,
    )
    assert 0.3 <= seconds < 20 and models == ["candidate"]
    assert process.poll() is not None and not _answers(port)  # Stopped, as asked.


def test_stopping_reaches_the_servers_child_processes(tmp_path: Path) -> None:
    port = _free_port()
    _, _, process = time_to_ready(
        _parent_with_server_child(port),
        f"http://127.0.0.1:{port}/v1",
        tmp_path / "s.log",
        timeout_s=20,
        poll_s=0.05,
        stop=True,
        grace_s=2,
    )
    assert not _answers(port)  # The child that served is gone too.
    assert not model_loading._group_alive(process.pid)  # Gone, or zombies only (macOS).


def test_a_server_already_on_the_port_is_refused_and_nothing_is_launched(tmp_path: Path) -> None:
    port = _free_port()
    old = __import__("subprocess").Popen(_server(port, 0.0, ["old"]), start_new_session=True)
    try:
        for _ in range(100):
            if _answers(port):
                break
            __import__("time").sleep(0.05)
        marker = tmp_path / "launched"
        command = [sys.executable, "-c", f"open({str(marker)!r}, 'w')"]
        with pytest.raises(ValueError, match="already answers"):
            time_to_ready(command, f"http://127.0.0.1:{port}/v1", tmp_path / "s.log", 5, 0.05)
        assert not marker.exists()
    finally:
        stop_server(old, grace_s=2)


def test_a_wait_that_ends_any_other_way_still_stops_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched = []
    real_popen = model_loading.subprocess.Popen

    def popen(*args: Any, **kwargs: Any) -> Any:
        launched.append(real_popen(*args, **kwargs))
        return launched[-1]

    def interrupted(*args: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(model_loading.subprocess, "Popen", popen)
    monkeypatch.setattr(model_loading, "_ready_models", interrupted)
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    with pytest.raises(KeyboardInterrupt):
        time_to_ready(command, "http://127.0.0.1:1/v1", tmp_path / "s.log", 10, 0.05, grace_s=2)
    assert launched[0].poll() is not None


def test_a_server_listing_no_model_or_a_list_body_is_not_ready(tmp_path: Path) -> None:
    port = _free_port()
    with pytest.raises(RuntimeError, match="not ready within"):
        time_to_ready(
            _server(port, 0.0, []), f"http://127.0.0.1:{port}/v1", tmp_path / "s.log", 1.0, 0.05
        )


def test_a_server_that_exits_first_fails_with_its_code(tmp_path: Path) -> None:
    command = [sys.executable, "-c", "import sys; sys.exit(3)"]
    with pytest.raises(RuntimeError, match="exited with code 3"):
        time_to_ready(command, "http://127.0.0.1:1/v1", tmp_path / "s.log", 10, 0.05)


def test_a_server_never_ready_is_stopped_at_the_timeout(tmp_path: Path) -> None:
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    with pytest.raises(RuntimeError, match="not ready within 0.5 s"):
        time_to_ready(command, "http://127.0.0.1:1/v1", tmp_path / "s.log", 0.5, 0.05, grace_s=2)


def _cli_argv(tmp_path: Path, port: int, out: Path, state: str = "warm") -> list[str]:
    argv = ["--state", state, "--base-url", f"http://127.0.0.1:{port}/v1", "--label", "test"]
    argv += ["--hardware", "laptop", "--out", str(out), "--log", str(tmp_path / "s.log")]
    return [*argv, "--poll-s", "0.05", "--grace-s", "2"]


def test_the_cli_appends_one_line_and_prints_the_readme_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "loading.jsonl"
    out.write_text('{"earlier": true}')  # Cut off without its newline.
    port = _free_port()
    model_loading.main(
        [*_cli_argv(tmp_path, port, out), "--stop", "--", *_server(port, 0.1, ["base"])]
    )
    lines = out.read_text().splitlines()
    assert lines[0] == '{"earlier": true}' and len(lines) == 2  # Appended on its own line.
    saved = json.loads(lines[1])
    assert (saved["state"], saved["hardware"], saved["poll_s"]) == ("warm", "laptop", 0.05)
    assert saved["models"] == ["base"]
    row = capsys.readouterr().out
    server = Path(sys.executable).name
    assert f"| {server} | test | laptop | warm |" in row


def test_the_cli_records_nothing_when_the_server_fails(tmp_path: Path) -> None:
    out = tmp_path / "loading.jsonl"
    argv = _cli_argv(tmp_path, 1, out, "cold")
    with pytest.raises(SystemExit, match="not measured"):
        model_loading.main([*argv, "--", sys.executable, "-c", "raise SystemExit(1)"])
    assert not out.exists()


def test_the_state_must_be_cold_or_warm(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        model_loading.main([*_cli_argv(tmp_path, 1, tmp_path / "o", "hot"), "--", "true"])


def test_the_printed_stop_command_kills_the_group(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    port = _free_port()
    model_loading.main([*_cli_argv(tmp_path, port, tmp_path / "o"), "--", *_server(port, 0, ["m"])])
    line = capsys.readouterr().out.strip().splitlines()[-1]
    pgid = int(line.rsplit("-", 1)[1])
    assert line.endswith(f"kill -- -{pgid}")
    os.killpg(pgid, signal.SIGTERM)


def test_the_grace_period_covers_a_child_still_shutting_down_after_the_launcher_exits(
    tmp_path: Path,
) -> None:
    # Like vLLM: the launcher exits at once on SIGTERM; its engine child needs 0.5 s to
    # clean up, then writes a marker. SIGKILL right after the launcher left would lose it.
    port, marker = _free_port(), tmp_path / "cleaned-up"
    child = f"""
import signal, sys, time
def done(*a):
    time.sleep(0.5)
    open({str(marker)!r}, "w").close()
    sys.exit(0)
signal.signal(signal.SIGTERM, done)
{_server_script(port, 0.0, ["candidate"])}
"""
    launcher = f"""
import signal, subprocess, sys
subprocess.Popen([sys.executable, "-c", {child!r}])
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
signal.pause()
"""
    _, _, process = time_to_ready(
        [sys.executable, "-c", launcher],
        f"http://127.0.0.1:{port}/v1",
        tmp_path / "s.log",
        timeout_s=20,
        poll_s=0.05,
        stop=True,
        grace_s=5,
    )
    assert marker.exists()  # The child finished its cleanup inside the grace period.
    assert not model_loading._group_alive(process.pid)  # Gone, or zombies only (macOS).


@pytest.mark.parametrize("name", ["timeout_s", "poll_s", "grace_s"])
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_non_finite_timer_limits_are_refused_before_launch(
    tmp_path: Path, name: str, value: float
) -> None:
    marker = tmp_path / "launched"
    limits = {"timeout_s": 5.0, "poll_s": 0.05, "grace_s": 1.0} | {name: value}
    command = [sys.executable, "-c", f"open({str(marker)!r}, 'w')"]
    with pytest.raises(ValueError, match="finite"):
        time_to_ready(command, "http://127.0.0.1:1/v1", tmp_path / "s.log", **limits)
    assert not marker.exists()
