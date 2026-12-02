"""The laptop trial: Qwen3-1.7B through Ollama, on a scripted Ollama server.

The server here is an httpx MockTransport. Everything behind it is real:
Training's connector in Ollama mode, Sandbox's runner and scorer.
"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from tunecheck.platform import laptop_trial
from tunecheck.platform.laptop_trial import (
    MODELS,
    OllamaModel,
    TrialLimits,
    TrialResult,
    ollama_host,
    ollama_model,
    run_trial,
    summary,
)

HOST = "http://localhost:11434"
DIGEST = "a" * 64


QWEN = {
    "name": "qwen3:1.7b",
    "model": "qwen3:1.7b",
    "digest": DIGEST,
    "details": {"quantization_level": "Q4_K_M"},
}


class FakeOllama:
    """Answers Ollama's version, tags and chat endpoints, and records every request.

    finish: the chat reply's finish_reason ("length" means cut off at the token limit).
    fail_after: chat requests answered before the server starts returning HTTP 500.
    thinks: how a reply thinks although the pin says off: None, "field" (a
        reasoning field) or "tag" (a <think> tag in the content).
    prefix: the path Ollama sits under behind a proxy; other paths get 404.
    """

    def __init__(
        self,
        models: list[dict[str, Any]] | None = None,
        finish: str = "stop",
        fail_after: int | None = None,
        thinks: str | None = None,
        prefix: str = "",
    ) -> None:
        self.models = [QWEN] if models is None else models
        self.finish = finish
        self.fail_after = fail_after
        self.thinks = thinks
        self.prefix = prefix  # A reverse proxy's path, which every request must keep.
        self.requests: list[httpx.Request] = []
        self.chats: list[dict[str, Any]] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path.removeprefix(self.prefix)
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.2"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": self.models})
        if path == "/v1/chat/completions":
            if self.fail_after is not None and len(self.chats) >= self.fail_after:
                return httpx.Response(500, text="model crashed")
            self.chats.append(json.loads(request.content))
            message = {"role": "assistant", "content": "Done."}
            if self.thinks == "field":
                message["reasoning"] = "The customer wants a refund."
            if self.thinks == "tag":
                message["content"] = "<think>The customer wants a refund.</think>Done."
            body = {
                "choices": [{"index": 0, "message": message, "finish_reason": self.finish}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5},
            }
            return httpx.Response(200, json=body)
        return httpx.Response(404)


SERVED = OllamaModel(name="qwen3:1.7b", digest=DIGEST, quantization="Q4_K_M", version="0.40.2")


@pytest.fixture(autouse=True)
def _no_ollama_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """The developer's own OLLAMA_HOST must not change what a test checks."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)


def _limits(**changes: Any) -> TrialLimits:
    return TrialLimits(**({"cases": 2, "max_turns": 3, "max_tokens": 64} | changes))


# Reading what Ollama serves


def test_ollama_reports_what_it_serves() -> None:
    assert ollama_model(HOST, "qwen3:1.7b", FakeOllama().client) == SERVED


@pytest.mark.parametrize("name", ["llama3.2", "qwen3:8b", "qwen3"])
def test_a_model_decision_0006_does_not_name_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="decision 0006"):
        ollama_model(HOST, name, FakeOllama().client)


def test_a_model_that_is_not_pulled_says_how_to_pull_it() -> None:
    with pytest.raises(ValueError, match="ollama pull qwen3:1.7b"):
        ollama_model(HOST, "qwen3:1.7b", FakeOllama(models=[]).client)


def test_a_model_with_no_digest_is_refused() -> None:
    fake = FakeOllama(models=[{"name": "qwen3:1.7b", "details": QWEN["details"]}])
    with pytest.raises(ValueError, match="digest"):
        ollama_model(HOST, "qwen3:1.7b", fake.client)


def test_the_quantization_comes_from_the_model_listing_alone() -> None:
    fake = FakeOllama()
    ollama_model(HOST, "qwen3:1.7b", fake.client)
    assert [request.url.path for request in fake.requests] == ["/api/version", "/api/tags"]


def test_a_model_listed_without_its_quantization_is_refused() -> None:
    fake = FakeOllama(models=[{key: QWEN[key] for key in ("name", "model", "digest")}])
    with pytest.raises(ValueError, match="quantization"):
        ollama_model(HOST, "qwen3:1.7b", fake.client)


@pytest.mark.parametrize(
    ("raw", "url"),
    [
        (None, "http://localhost:11434"),
        ("  ", "http://localhost:11434"),
        ("http://localhost:11434/", "http://localhost:11434"),
        ("127.0.0.1:11434", "http://127.0.0.1:11434"),  # OLLAMA_HOST's usual form.
        ("gpu-box", "http://gpu-box:11434"),
        ("https://ollama.example:443", "https://ollama.example:443"),
        ("[::1]:8080", "http://[::1]:8080"),
        # Ollama's own rules: a scheme without a port means that scheme's port.
        ("http://gpu-box", "http://gpu-box:80"),
        ("https://ollama.example", "https://ollama.example:443"),
        ("::1", "http://[::1]:11434"),  # A bare IPv6 address.
        (":11434", "http://127.0.0.1:11434"),  # No host means this machine.
        # A path is kept as a prefix, for Ollama behind a reverse proxy.
        ("https://ollama.example/proxy", "https://ollama.example:443/proxy"),
        ("http://box:8080/a/b/", "http://box:8080/a/b"),
    ],
)
def test_a_host_reads_the_way_ollama_reads_it(raw: str | None, url: str) -> None:
    assert ollama_host(raw) == url


@pytest.mark.parametrize(
    "raw",
    [
        "ftp://box",
        "http://box/pro xy",  # A path that is not plain segments.
        "http://box/proxy%oops",  # A percent escape needs two hex digits.
        "box?x=1",
        "box#frag",
        "user:pw@box",  # A login, which would otherwise be dropped without a word.
        "box:notaport",
        "box:0",
        "box:65536",
        "box;x",
        "[::1",
        "fe80::1%en0",
    ],
)
def test_a_host_ollama_could_not_be_at_is_refused(raw: str) -> None:
    with pytest.raises(ValueError, match="host"):
        ollama_host(raw)


def test_ollama_not_running_says_how_to_start_it() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(ValueError, match="ollama serve"):
        ollama_model(HOST, "qwen3:1.7b", client)


# Running the cases


def test_each_case_is_run_scored_and_saved_with_what_served_it(tmp_path: Path) -> None:
    fake = FakeOllama()
    result = run_trial(HOST, SERVED, _limits(), tmp_path / "out", client=fake.client)
    assert result.stopped is None and len(result.scores) == 2
    assert not any(score.task_success for score in result.scores)  # It only talks.
    saved = sorted((tmp_path / "out").glob("0*.json"))
    assert len(saved) == 2
    episode = json.loads(saved[0].read_text())["episode"]
    assert (episode["runtime"], episode["precision"]) == ("ollama-0.40.2", "Q4_K_M")
    assert episode["base_model"] == "Qwen/Qwen3-1.7B" and episode["thinking_mode"] is False
    settings = json.loads((tmp_path / "out" / "settings.json").read_text())["settings"]
    assert settings["base_revision"] == f"ollama:{DIGEST}"
    # Thinking is pinned off the way Ollama honors, on the model it named.
    assert all(chat["model"] == "qwen3:1.7b" for chat in fake.chats)
    assert all(chat.get("reasoning_effort") == "none" for chat in fake.chats)


def test_the_fallback_model_is_recorded_as_itself(tmp_path: Path) -> None:
    fake = FakeOllama(models=[QWEN | {"name": "qwen3:0.6b", "model": "qwen3:0.6b"}])
    served = ollama_model(HOST, "qwen3:0.6b", fake.client)
    run_trial(HOST, served, _limits(cases=1), tmp_path / "out", client=fake.client)
    episode = json.loads(next((tmp_path / "out").glob("01-*.json")).read_text())["episode"]
    assert episode["base_model"] == MODELS["qwen3:0.6b"] == "Qwen/Qwen3-0.6B"


def test_a_digest_with_its_sha256_prefix_is_recorded_without_it(tmp_path: Path) -> None:
    served = OllamaModel("qwen3:1.7b", f"sha256:{DIGEST}", "Q4_K_M", "0.40.2")
    run_trial(HOST, served, _limits(cases=1), tmp_path / "out", client=FakeOllama().client)
    settings = json.loads((tmp_path / "out" / "settings.json").read_text())["settings"]
    assert settings["base_revision"] == f"ollama:{DIGEST}"


def test_a_reply_cut_off_at_max_tokens_is_counted_as_an_error_episode(tmp_path: Path) -> None:
    fake = FakeOllama(finish="length")
    result = run_trial(HOST, SERVED, _limits(), tmp_path / "out", client=fake.client)
    assert [score.episode_status for score in result.scores] == ["error", "error"]
    assert "episodes that ended in an error: 2 of 2" in summary(result, SERVED)


def test_a_server_failure_keeps_the_finished_cases_and_says_where_it_stopped(
    tmp_path: Path,
) -> None:
    fake = FakeOllama(fail_after=1)  # Case 1 finishes in one turn; case 2 hits the 500.
    result = run_trial(HOST, SERVED, _limits(cases=3), tmp_path / "out", client=fake.client)
    assert len(result.scores) == 1 and result.stopped is not None
    assert result.stopped.startswith("case 2 ")
    assert len(list((tmp_path / "out").glob("0*.json"))) == 1  # Case 1 is on disk.
    assert "STOPPED after 1 of 3 cases" in summary(result, SERVED)


def test_a_folder_that_exists_is_refused_so_two_trials_never_mix(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        run_trial(HOST, SERVED, _limits(), tmp_path / "out", client=FakeOllama().client)


@pytest.mark.parametrize(
    "changes",
    [
        {"cases": 0},
        {"cases": -1},
        {"cases": 26},  # More than the draft suite holds.
        {"cases": 2.0},
        {"max_turns": 0},
        {"max_tokens": 0},
        {"max_elapsed_s": 0},
        {"max_elapsed_s": True},
        {"max_elapsed_s": float("inf")},  # Would write Infinity into settings.json.
        {"max_elapsed_s": float("nan")},
    ],
)
def test_a_limit_out_of_range_is_refused_before_anything_runs(
    changes: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(ValueError):
        run_trial(HOST, SERVED, _limits(**changes), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_served_model_outside_decision_0006_is_refused(tmp_path: Path) -> None:
    served = OllamaModel("llama3.2", DIGEST, "Q4_K_M", "0.40.2")
    with pytest.raises(ValueError, match="model must be one of"):
        run_trial(HOST, served, _limits(), tmp_path / "out")


@pytest.mark.parametrize("thinks", ["field", "tag"])
def test_ollama_ignoring_the_thinking_pin_stops_the_trial_and_scores_nothing(
    thinks: str,
    tmp_path: Path,
) -> None:
    fake = FakeOllama(thinks=thinks)
    result = run_trial(HOST, SERVED, _limits(), tmp_path / "out", client=fake.client)
    assert [chat["reasoning_effort"] for chat in fake.chats] == ["none"]  # Pinned off.
    assert result.scores == [] and result.stopped is not None
    assert "thinking pin" in result.stopped
    assert not list((tmp_path / "out").glob("0*.json"))  # Not scored as the model's choice.


# The summary and the command line


def test_the_summary_says_it_is_not_a_result_and_puts_n_beside_each_count(tmp_path: Path) -> None:
    result = run_trial(HOST, SERVED, _limits(), tmp_path / "out", client=FakeOllama().client)
    text = summary(result, SERVED)
    assert text.startswith("Laptop trial: not a TuneCheck run and not a result.")
    assert "Qwen/Qwen3-1.7B" in text and "task succeeded: 0 of 2 cases" in text
    assert "summed over 2 cases" in text and str(tmp_path / "out") in text
    assert "STOPPED" not in text


def test_the_summary_of_an_empty_stopped_trial_still_reads(tmp_path: Path) -> None:
    result = TrialResult(planned=3, out_dir=tmp_path, stopped="case 1 (c): down")
    assert "STOPPED after 0 of 3 cases" in summary(result, SERVED)


def test_the_cli_prints_the_summary_on_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    laptop_trial.main(["--cases", "1", "--max-turns", "2", "--out", str(out)], FakeOllama().client)
    printed = capsys.readouterr().out
    assert printed.startswith("Laptop trial: not a TuneCheck run") and "of 1 cases" in printed
    assert (out / "settings.json").is_file()


def test_the_cli_prints_what_finished_then_exits_when_the_server_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--cases", "3", "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="stopped early after 1 cases"):
        laptop_trial.main(argv, FakeOllama(fail_after=1).client)
    assert "STOPPED after 1 of 3 cases" in capsys.readouterr().out


def test_the_cli_stops_with_a_message_when_ollama_is_down(tmp_path: Path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(SystemExit, match="ollama serve"):
        laptop_trial.main(["--out", str(tmp_path / "out")], client)


def test_the_cli_refuses_a_model_decision_0006_does_not_name() -> None:
    with pytest.raises(SystemExit):
        laptop_trial.main(["--model", "llama3.2"])


def test_the_cli_refuses_an_infinite_time_limit_before_writing_settings(tmp_path: Path) -> None:
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="finite number above 0"):
        laptop_trial.main(["--max-elapsed-s", "inf", "--out", str(out)], FakeOllama().client)
    assert not (out / "settings.json").exists()


def test_the_cli_checks_limits_and_the_folder_before_calling_ollama(tmp_path: Path) -> None:
    (tmp_path / "taken").mkdir()
    for argv, message in (
        (["--cases", "0", "--out", str(tmp_path / "new")], "cases must be"),
        (["--out", str(tmp_path / "taken")], "exists"),
        (["--host", "ftp://box", "--out", str(tmp_path / "new")], "host"),
    ):
        fake = FakeOllama()
        with pytest.raises(SystemExit, match=message):
            laptop_trial.main(argv, fake.client)
        assert fake.requests == []


def test_the_cli_reads_ollama_host_when_no_host_is_given(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11500")
    fake = FakeOllama()
    laptop_trial.main(
        ["--cases", "1", "--max-turns", "1", "--out", str(tmp_path / "o")], fake.client
    )
    assert {(r.url.host, r.url.port) for r in fake.requests} == {("127.0.0.1", 11500)}


def test_the_cli_prefers_host_over_ollama_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11500")
    fake = FakeOllama()
    argv = ["--host", "box:11600", "--cases", "1", "--max-turns", "1", "--out", str(tmp_path / "o")]
    laptop_trial.main(argv, fake.client)
    assert {(r.url.host, r.url.port) for r in fake.requests} == {("box", 11600)}


def test_an_output_folder_that_cannot_be_made_is_refused_before_ollama(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("not a folder")
    (tmp_path / "locked").mkdir(mode=0o500)
    (tmp_path / "link").symlink_to(tmp_path / "gone")  # A broken link.
    for out, error in (
        (tmp_path / "file" / "out", NotADirectoryError),
        (tmp_path / "locked" / "a" / "out", PermissionError),
        (tmp_path / "link", FileExistsError),
    ):
        with pytest.raises(error):
            laptop_trial.check_trial(_limits(), out)
        fake = FakeOllama()
        with pytest.raises(SystemExit, match="cannot make|exists"):
            laptop_trial.main(["--out", str(out)], fake.client)
        assert fake.requests == []


def test_run_trial_makes_the_same_checks_as_check_trial(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("not a folder")
    with pytest.raises(NotADirectoryError):
        run_trial(HOST, SERVED, _limits(), tmp_path / "file" / "out", client=FakeOllama().client)


@pytest.mark.parametrize("prefix", ["/proxy", "/proxy/v1:beta@team"])
def test_a_proxy_path_on_the_host_is_kept_on_every_request(tmp_path: Path, prefix: str) -> None:
    fake = FakeOllama(prefix=prefix)
    argv = ["--host", f"https://ollama.example{prefix}", "--cases", "1", "--max-turns", "1"]
    laptop_trial.main([*argv, "--out", str(tmp_path / "o")], fake.client)
    paths = [request.url.path for request in fake.requests]
    assert f"{prefix}/api/tags" in paths and f"{prefix}/v1/chat/completions" in paths
    assert all(path.startswith(f"{prefix}/") for path in paths)


def test_a_broken_link_above_the_output_folder_is_refused_before_ollama(tmp_path: Path) -> None:
    (tmp_path / "link").symlink_to(tmp_path / "gone")
    out = tmp_path / "link" / "child" / "out"
    with pytest.raises(FileExistsError, match="broken link"):
        laptop_trial.check_trial(_limits(), out)
    fake = FakeOllama()
    with pytest.raises(SystemExit, match="broken link"):
        laptop_trial.main(["--out", str(out)], fake.client)
    assert fake.requests == []
