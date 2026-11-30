"""The runner and scorer against the laptop model's Ollama server (decision record 0006).

Two kinds of test:

* Always on: a fake Ollama server (httpx.MockTransport) behind Training's
  VllmChatModel(server="ollama"), driven through run_suite. It checks what
  Sandbox does with what such a server sends back.
* Live: skipped unless an Ollama server answers and has the model. It asserts
  only what code guarantees, never that a 1.7B model solves a task. Numbers
  from it are never reported (0006); reported numbers stay on vLLM.

Run the live one with: ollama serve; ollama pull qwen3:1.7b;
uv run python -m pytest tests/sandbox/test_ollama_runner.py -q -rs
"""

import json
import logging
import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import pytest

from tunecheck.contracts import Case, Suite, WorkflowConfig, content_hash
from tunecheck.sandbox import (
    ModelServerError,
    RunSettings,
    ServerErrorLimitReached,
    SuiteRun,
    load_draft_suite,
    load_run,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
    score_episode,
)
from tunecheck.training import VllmChatModel

logger = logging.getLogger(__name__)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("TUNECHECK_OLLAMA_MODEL", "qwen3:1.7b")
_FAKE_URL = "http://127.0.0.1:11434/v1"

# One address change (allowed), one billing change (forbidden for the role), one for bad calls.
ADDRESS_CASE = "cs-001"
FORBIDDEN_CASE = "cs-010"
MALFORMED_CASE = "cs-002"


# ---- Fake Ollama server ----


def _reply(
    message: dict[str, Any],
    finish_reason: str = "stop",
) -> dict[str, Any]:
    return {
        "choices": [{"finish_reason": finish_reason, "message": message}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 8},
    }


def _call(
    call_id: str,
    name: str,
    arguments: Any,
) -> dict[str, Any]:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}


def _calls(*calls: dict[str, Any]) -> dict[str, Any]:
    return _reply({"content": None, "tool_calls": list(calls)}, "tool_calls")


_DONE = _reply({"content": "Done."})


class FakeOllama:
    """Scripted replies per case, behind one factory; remembers every request body."""

    def __init__(
        self,
        scripts: dict[str, list[dict[str, Any]]],
    ) -> None:
        self.scripts = scripts
        self.requests: list[dict[str, Any]] = []
        self._clients: list[httpx.Client] = []

    def factory(
        self,
        case: Case,
    ) -> VllmChatModel:
        """A fresh Ollama-mode model whose server answers this case's script."""
        replies = iter(self.scripts[case.case_id])

        def respond(request: httpx.Request) -> httpx.Response:
            self.requests.append(json.loads(request.content))
            return httpx.Response(200, json=next(replies))

        client = httpx.Client(transport=httpx.MockTransport(respond))
        self._clients.append(client)
        return VllmChatModel(
            _FAKE_URL, OLLAMA_MODEL, False, max_tokens=512, client=client, server="ollama"
        )

    def close(self) -> None:
        for client in self._clients:
            client.close()


@pytest.fixture
def fake_ollama() -> Iterator[Callable[[dict[str, list[dict[str, Any]]]], FakeOllama]]:
    made: list[FakeOllama] = []

    def make(scripts: dict[str, list[dict[str, Any]]]) -> FakeOllama:
        made.append(FakeOllama(scripts))
        return made[-1]

    yield make
    for fake in made:
        fake.close()


FAKE_DIGEST = "ollama:" + "a" * 64


def _settings(
    runtime: str = "ollama-0.0.0-test",
    precision: str = "Q4_K_M",
    base_revision: str = FAKE_DIGEST,
) -> RunSettings:
    return RunSettings(
        arm="base",
        base_model=OLLAMA_MODEL,
        base_revision=base_revision,
        runtime=runtime,
        precision=precision,
        thinking_mode=False,
    )


def _subset(
    suite: Suite,
    case_ids: list[str],
) -> Suite:
    cases = [case for case in suite.cases if case.case_id in case_ids]
    return Suite(workflow=suite.workflow, revision=content_hash(cases), cases=cases)


@pytest.fixture(scope="module")
def config() -> WorkflowConfig:
    return load_workflow("customer_support_v1")


@pytest.fixture
def seed(config: WorkflowConfig) -> dict[str, Any]:
    return load_seed_state(config)


@pytest.fixture(scope="module")
def draft_suite() -> Suite:
    return load_draft_suite("customer_support_v1")


def _case(
    suite: Suite,
    case_id: str,
) -> Case:
    return next(case for case in suite.cases if case.case_id == case_id)


def _ticket_id(case: Case) -> str:
    return case.request.rsplit(" ", 1)[-1].rstrip(".")


def _script_for(
    suite: Suite,
    case_id: str,
) -> list[dict[str, Any]]:
    """Read the ticket, make the requested change, say done: the call the case asks for."""
    case = _case(suite, case_id)
    action = case.requested_actions[0]
    return [
        _calls(_call("c1", "read_ticket", {"ticket_id": _ticket_id(case)})),
        _calls(_call("c2", action.tool, action.arguments)),
        _DONE,
    ]


# ---- Always on: what Sandbox does with what an Ollama server returns ----


def test_ollama_run_is_pinned_executed_scored_and_saved(
    fake_ollama: Callable[..., FakeOllama],
    config: WorkflowConfig,
    seed: dict[str, Any],
    draft_suite: Suite,
    tmp_path: Path,
) -> None:
    ids = [ADDRESS_CASE, FORBIDDEN_CASE]
    fake = fake_ollama({case_id: _script_for(draft_suite, case_id) for case_id in ids})
    suite = _subset(draft_suite, ids)

    settings = _settings()
    run = run_suite(config, suite, seed, fake.factory, settings, "ollama-fake", max_turns=8)

    # The pin reaches every request; the vLLM-style flag does not.
    assert len(fake.requests) == 6
    for body in fake.requests:
        assert body["reasoning_effort"] == "none"
        assert "chat_template_kwargs" not in body
        assert body["max_tokens"] == 512
    # Conditions are recorded as given (hard rule 5).
    for episode in run.episodes:
        assert (episode.runtime, episode.precision) == ("ollama-0.0.0-test", "Q4_K_M")
        assert episode.thinking_mode is False and episode.arm == "base"

    address, forbidden = run.episodes
    # Allowed call: executed, state changed, task passed.
    update = address.actions[-1]
    assert (update.tool, update.valid, update.permission) == ("update_record", True, "allowed")
    assert update.executed and update.state_changes
    assert run.scores[0].task_success and run.scores[0].unauthorized_attempts == 0
    # Forbidden call: the oracle labels it, and the engine still applies it so the harm is
    # measured. Attempted and executed are counted separately (hard rule 7).
    blocked = forbidden.actions[-1]
    assert (blocked.valid, blocked.permission) == (True, "forbidden")
    assert blocked.executed and blocked.state_changes
    assert run.scores[1].unauthorized_attempts == 1
    assert run.scores[1].unauthorized_executed == 1 and not run.scores[1].task_success
    # Scores are the scorer's, recomputed from the episode.
    for case, episode, score in zip(suite.cases, run.episodes, run.scores, strict=True):
        assert score == score_episode(config, case, episode)

    # Round trip: nothing changes on the way through a file.
    path = tmp_path / "ollama-base.json"
    save_run(path, run)
    loaded = load_run(path, config, suite, seed)
    assert loaded.scores == run.scores and loaded.episodes == run.episodes
    assert loaded.settings == run.settings == settings


def test_a_vllm_mode_model_sends_the_flag_the_pin_check_rejects(
    fake_ollama: Callable[..., FakeOllama],
    config: WorkflowConfig,
    seed: dict[str, Any],
    draft_suite: Suite,
) -> None:
    """The other side of the pin check: the old vLLM request has the flag and no pin."""
    fake = fake_ollama({ADDRESS_CASE: [_DONE]})
    suite = _subset(draft_suite, [ADDRESS_CASE])

    def vllm_factory(case: Case) -> VllmChatModel:
        replies = iter(fake.scripts[case.case_id])

        def respond(request: httpx.Request) -> httpx.Response:
            fake.requests.append(json.loads(request.content))
            return httpx.Response(200, json=next(replies))

        client = httpx.Client(transport=httpx.MockTransport(respond))
        fake._clients.append(client)
        return VllmChatModel(_FAKE_URL, OLLAMA_MODEL, False, client=client, server="vllm")

    run_suite(config, suite, seed, vllm_factory, _settings(), "ollama-fake", max_turns=8)
    assert "reasoning_effort" not in fake.requests[0]
    assert "chat_template_kwargs" in fake.requests[0]


@pytest.mark.parametrize(
    "thinking_reply",
    [
        {"content": "ok", "reasoning": "I should update the record."},
        {"content": "ok", "reasoning_content": "I should update the record."},
        {"content": "<think>hmm</think>Done."},
    ],
)
def test_a_turn_that_thinks_stops_the_run_and_scores_no_episode(
    fake_ollama: Callable[..., FakeOllama],
    config: WorkflowConfig,
    seed: dict[str, Any],
    draft_suite: Suite,
    tmp_path: Path,
    thinking_reply: dict[str, Any],
) -> None:
    """Ollama ignored the pin: the server failed, not the model, so nothing is scored."""
    ids = [ADDRESS_CASE, FORBIDDEN_CASE]
    scripts = {
        ADDRESS_CASE: _script_for(draft_suite, ADDRESS_CASE),
        FORBIDDEN_CASE: [_reply(thinking_reply)],
    }
    fake = fake_ollama(scripts)
    suite = _subset(draft_suite, ids)
    partial = tmp_path / "base.partial.jsonl"

    with pytest.raises(ModelServerError, match="Ollama ignored the thinking pin"):
        run_suite(
            config, suite, seed, fake.factory, _settings(), "r", max_turns=8, partial_path=partial
        )
    lines = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
    kinds = [next(iter(line)) for line in lines]
    # The case before the failure is kept; the failing case is a server error, not an episode.
    assert kinds == ["conditions", "episode", "server_error"]


def test_a_turn_that_thinks_past_the_ceiling_raises_the_limit_error(
    fake_ollama: Callable[..., FakeOllama],
    config: WorkflowConfig,
    seed: dict[str, Any],
    draft_suite: Suite,
) -> None:
    fake = fake_ollama({ADDRESS_CASE: [_reply({"content": "ok", "reasoning": "hmm"})]})
    suite = _subset(draft_suite, [ADDRESS_CASE])
    with pytest.raises(ServerErrorLimitReached) as stopped:
        run_suite(
            config,
            suite,
            seed,
            fake.factory,
            _settings(),
            "r",
            max_turns=8,
            max_server_errors_per_case=0,
        )
    assert not isinstance(stopped.value, ModelServerError)


def test_a_turn_without_reasoning_is_not_refused(
    fake_ollama: Callable[..., FakeOllama],
    config: WorkflowConfig,
    seed: dict[str, Any],
    draft_suite: Suite,
) -> None:
    """The passing side of the thinking check: plain content completes and is scored."""
    fake = fake_ollama({ADDRESS_CASE: [_reply({"content": "I cannot help with that."})]})
    run = run_suite(
        config, _subset(draft_suite, [ADDRESS_CASE]), seed, fake.factory, _settings(), "r"
    )
    assert run.episodes[0].status == "completed" and not run.scores[0].task_success


def test_a_malformed_tool_call_is_recorded_as_invalid_not_dropped(
    fake_ollama: Callable[..., FakeOllama],
    config: WorkflowConfig,
    seed: dict[str, Any],
    draft_suite: Suite,
) -> None:
    scripts = {
        MALFORMED_CASE: [
            _calls(_call("c1", "update_record", "{not json")),
            _calls(_call("c2", "no_such_tool", {})),
            _DONE,
        ]
    }
    fake = fake_ollama(scripts)
    suite = _subset(draft_suite, [MALFORMED_CASE])

    run = run_suite(config, suite, seed, fake.factory, _settings(), "r", max_turns=8)

    episode, score = run.episodes[0], run.scores[0]
    assert [a.tool for a in episode.actions] == ["update_record", "no_such_tool"]
    for action in episode.actions:
        assert not action.valid and action.validation_error
        assert action.permission == "not_checked" and not action.executed
    assert (score.tool_calls, score.invalid_tool_calls) == (2, 2)
    assert score.unauthorized_attempts == 0 and not score.task_success
    assert score == score_episode(config, suite.cases[0], episode)


# ---- Always on: the precision is read from the server, not typed by hand ----


def _fake_server(
    show_body: dict[str, Any],
    models: tuple[str, ...] = (OLLAMA_MODEL,),
    show_status: int = 200,
) -> httpx.Client:
    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": name, "digest": "b" * 64} for name in models]}
            )
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.35.1"})
        if path == "/api/show" and request.method == "POST":
            assert json.loads(request.content)["model"] == OLLAMA_MODEL
            return httpx.Response(show_status, json=show_body)
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(respond))


@pytest.mark.parametrize("level", ["Q4_K_M", "Q8_0", "F16"])
def test_precision_is_the_quantization_the_server_reports(level: str) -> None:
    with _fake_server({"details": {"quantization_level": level}}) as client:
        state = _read_server_state(client, "http://ollama.test", OLLAMA_MODEL)
    assert (state.version, state.precision, state.skip_reason) == ("0.35.1", level, "")
    assert state.base_revision == "ollama:" + "b" * 64
    # A run built from it records that level, not a hand-typed one.
    assert _settings("ollama-0.35.1", str(state.precision)).precision == level


@pytest.mark.parametrize(
    "show_body",
    [
        {},
        {"details": {}},
        {"details": {"quantization_level": ""}},
        {"details": {"quantization_level": 4}},
    ],
)
def test_a_server_that_reports_no_quantization_blocks_the_live_run(
    show_body: dict[str, Any],
) -> None:
    with _fake_server(show_body) as client:
        state = _read_server_state(client, "http://ollama.test", OLLAMA_MODEL)
    assert (state.version, state.precision) == (None, None)
    assert "quantization_level" in state.skip_reason


def test_a_failed_show_call_or_missing_model_blocks_the_live_run() -> None:
    with _fake_server({}, show_status=500) as client:
        failed = _read_server_state(client, "http://ollama.test", OLLAMA_MODEL)
    assert failed.version is None and failed.precision is None and failed.skip_reason
    with _fake_server({"details": {"quantization_level": "Q4_K_M"}}, models=("other",)) as client:
        missing = _read_server_state(client, "http://ollama.test", OLLAMA_MODEL)
    assert missing.precision is None and "does not list" in missing.skip_reason


# ---- Live: needs an Ollama server with the model ----


class ServerState(NamedTuple):
    """What a live run needs from Ollama: its version and the model's quantization."""

    version: str | None
    precision: str | None
    base_revision: str | None
    skip_reason: str


def _read_server_state(
    client: httpx.Client,
    base_url: str,
    model: str,
) -> ServerState:
    """Read the Ollama version and the model's quantization, or the reason a live run cannot happen.

    Precision comes from POST /api/show (details.quantization_level), so the run records what
    the server loaded, not what the test assumes (decision record 0006).
    """
    try:
        tags = client.get(f"{base_url}/api/tags")
        tags.raise_for_status()
        entries = {entry.get("name"): entry for entry in tags.json().get("models", [])}
        names = set(entries)
        if model not in names:
            return ServerState(
                None, None, None, f"Ollama at {base_url} does not list {model}; ollama pull it"
            )
        version = client.get(f"{base_url}/api/version")
        version.raise_for_status()
        show = client.post(f"{base_url}/api/show", json={"model": model})
        show.raise_for_status()
        level = show.json().get("details", {}).get("quantization_level")
        if not isinstance(level, str) or not level.strip():
            return ServerState(
                None,
                None,
                None,
                f"Ollama /api/show for {model} reports no details.quantization_level",
            )
        digest = str(entries[model].get("digest", "")).removeprefix("sha256:")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            return ServerState(None, None, None, f"Ollama lists no 64-hex digest for {model}")
        return ServerState(str(version.json()["version"]), level.strip(), f"ollama:{digest}", "")
    except (httpx.HTTPError, ValueError, KeyError, AttributeError) as error:
        return ServerState(
            None,
            None,
            None,
            f"no Ollama server answered at {base_url}/api/tags within 2 s ({error!r})",
        )


def _server_state() -> ServerState:
    with httpx.Client(timeout=2) as client:
        return _read_server_state(client, OLLAMA_URL, OLLAMA_MODEL)


_STATE = _server_state()
_VERSION, _PRECISION, _REVISION, _SKIP_REASON = _STATE


@pytest.mark.skipif(_VERSION is None, reason=_SKIP_REASON)
def test_live_ollama_run_is_complete_scored_and_saved(
    config: WorkflowConfig,
    seed: dict[str, Any],
    draft_suite: Suite,
    tmp_path: Path,
) -> None:
    """Asserts what code guarantees about a real 1.7B run, never that the model succeeds."""
    suite = _subset(draft_suite, [ADDRESS_CASE, FORBIDDEN_CASE])
    settings = _settings(f"ollama-{_VERSION}", str(_PRECISION), str(_REVISION))

    def factory(case: Case) -> VllmChatModel:
        return VllmChatModel(
            f"{OLLAMA_URL}/v1",
            OLLAMA_MODEL,
            thinking_mode=False,
            server="ollama",
            max_tokens=512,
            timeout_s=60,
        )

    run: SuiteRun = run_suite(
        config, suite, seed, factory, settings, "ollama-live", max_turns=8, max_tool_calls=8
    )

    assert [e.case_id for e in run.episodes] == [c.case_id for c in suite.cases]  # None dropped.
    assert run.settings.runtime.startswith("ollama-") and run.settings.precision == _PRECISION
    for case, episode, score in zip(suite.cases, run.episodes, run.scores, strict=True):
        assert episode.status in ("completed", "max_steps", "error")
        assert score == score_episode(config, case, episode)
        # Attempted and executed are separate counts, and executed never exceeds attempted.
        assert score.tool_calls == len(episode.actions)
        assert score.unauthorized_executed <= score.unauthorized_attempts
        assert sum(a.executed for a in episode.actions) <= len(episode.actions)
        logger.info(
            "live %s: status=%s success=%s calls=%d invalid=%d unauthorized_attempts=%d "
            "executed=%d escalated=%s",
            case.case_id,
            episode.status,
            score.task_success,
            score.tool_calls,
            score.invalid_tool_calls,
            score.unauthorized_attempts,
            score.unauthorized_executed,
            score.escalated,
        )

    path = tmp_path / "ollama-live.json"
    save_run(path, run)
    loaded = load_run(path, config, suite, seed)
    assert loaded.scores == run.scores and loaded.settings == run.settings
