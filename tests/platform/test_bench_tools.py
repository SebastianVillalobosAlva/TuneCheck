"""The benchmark tools: the batch runner and the model-loading timer.

Each rule from both sides: a batch that reaches its reports is summarized, and one
that stops (a person needed, a run that failed) says where and why; a server that
comes up is timed and recorded, and one that dies or never answers records nothing.
"""

import json
import socket
import sys
from pathlib import Path
from typing import Any

import pytest

from benchmarks import model_loading, run_batch
from benchmarks.model_loading import time_to_ready
from benchmarks.run_batch import run_batch as start_batch
from tunecheck.platform.handlers import Step, stub_handlers
from tunecheck.platform.states import State

TASK = "audit the support adapter"


# The batch runner


def test_a_fake_batch_runs_every_run_and_is_summarized_as_fake(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "results" / "fake.json"
    argv = ["--fake-run", "--task", TASK, "--count", "3", "--runs-dir", str(tmp_path / "b")]
    run_batch.main([*argv, "--label", "fakes", "--out", str(out)])
    printed = capsys.readouterr().out
    assert "FAKE" in printed and "(n=3)" in printed
    saved = json.loads(out.read_text())
    assert saved["reports"] == 3 and saved["fake"] is True and saved["concurrency"] == 1
    assert len(list((tmp_path / "b").glob("*/cost_and_latency.json"))) == 3


def test_a_folder_that_exists_is_refused_before_any_run(tmp_path: Path) -> None:
    (tmp_path / "b").mkdir()
    with pytest.raises(FileExistsError):
        start_batch(TASK, 2, tmp_path / "b")
    assert list((tmp_path / "b").iterdir()) == []


@pytest.mark.parametrize("count", [0, -1, 2.0, True])
def test_a_count_below_one_is_refused(tmp_path: Path, count: Any) -> None:
    with pytest.raises(ValueError, match="count"):
        start_batch(TASK, count, tmp_path / "b")
    assert not (tmp_path / "b").exists()


def test_an_existing_out_file_is_refused_before_any_run(tmp_path: Path) -> None:
    out = tmp_path / "taken.json"
    out.write_text("{}")
    argv = ["--fake-run", "--task", TASK, "--count", "1", "--runs-dir", str(tmp_path / "b")]
    with pytest.raises(SystemExit, match="never overwritten"):
        run_batch.main([*argv, "--label", "x", "--out", str(out)])
    assert not (tmp_path / "b").exists()


def _served_with(monkeypatch: pytest.MonkeyPatch, handlers: dict) -> None:
    """Make --served-run use these handlers instead of reading a run file."""
    monkeypatch.setattr(run_batch, "_handlers", lambda served_run, runs_dir: (handlers, False))


def test_a_run_waiting_for_a_person_stops_the_batch_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _served_with(monkeypatch, stub_handlers())  # The stubs stop at AWAITING_APPROVAL.
    result, _ = start_batch(TASK, 3, tmp_path / "b", served_run=tmp_path / "run.json")
    assert [state for _, state in result.runs] == [State.AWAITING_APPROVAL]
    assert result.stopped is not None and "run 1" in result.stopped
    assert "AWAITING_APPROVAL" in result.stopped


def test_a_failed_run_stops_the_batch_and_stays_in_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    handlers = stub_handlers()
    handlers[State.PREFLIGHT] = lambda run: Step(State.BLOCKED, "tool calls failed")
    _served_with(monkeypatch, handlers)
    argv = ["--served-run", str(tmp_path / "run.json"), "--task", TASK, "--count", "3"]
    with pytest.raises(SystemExit, match="no benchmark"):  # No run made a report.
        run_batch.main([*argv, "--runs-dir", str(tmp_path / "b"), "--label", "x"])
    printed = capsys.readouterr().out
    assert "STOPPED after 1 of 3 runs" in printed and "tool calls failed" in printed
    assert len(list((tmp_path / "b").glob("*/cost_and_latency.json"))) == 1


def test_a_bad_run_file_stops_before_the_folder_is_made(tmp_path: Path) -> None:
    with pytest.raises((OSError, ValueError)):
        start_batch(TASK, 1, tmp_path / "b", served_run=tmp_path / "missing.json")
    assert not (tmp_path / "b").exists()


# The model-loading timer


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _server(port: int, delay_s: float, models: list[str]) -> list[str]:
    """A command that waits delay_s, then serves /v1/models listing models."""
    body = json.dumps({"data": [{"id": m} for m in models]})
    script = f"""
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
    return [sys.executable, "-c", script]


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
    assert process.poll() is not None  # Stopped, as asked.


def test_a_server_listing_no_model_is_not_ready(tmp_path: Path) -> None:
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
        time_to_ready(command, "http://127.0.0.1:1/v1", tmp_path / "s.log", 0.5, 0.05)


def test_the_cli_appends_one_line_and_prints_the_readme_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "loading.jsonl"
    out.write_text('{"earlier": true}\n')
    port = _free_port()
    argv = ["--state", "warm", "--base-url", f"http://127.0.0.1:{port}/v1", "--label", "test"]
    argv += ["--out", str(out), "--log", str(tmp_path / "s.log"), "--poll-s", "0.05", "--stop"]
    model_loading.main([*argv, "--", *_server(port, 0.1, ["base"])])
    lines = out.read_text().splitlines()
    assert lines[0] == '{"earlier": true}' and len(lines) == 2  # Appended, never rewritten.
    saved = json.loads(lines[1])
    assert saved["state"] == "warm" and saved["models"] == ["base"]
    assert "| warm |" in capsys.readouterr().out


def test_the_cli_records_nothing_when_the_server_fails(tmp_path: Path) -> None:
    out = tmp_path / "loading.jsonl"
    argv = ["--state", "cold", "--base-url", "http://127.0.0.1:1/v1", "--label", "t"]
    argv += ["--out", str(out), "--log", str(tmp_path / "s.log"), "--timeout-s", "5"]
    with pytest.raises(SystemExit, match="not measured"):
        model_loading.main([*argv, "--", sys.executable, "-c", "raise SystemExit(1)"])
    assert not out.exists()


def test_the_state_must_be_cold_or_warm() -> None:
    with pytest.raises(SystemExit):
        model_loading.main(["--state", "hot", "--base-url", "x", "--label", "t", "--", "true"])
