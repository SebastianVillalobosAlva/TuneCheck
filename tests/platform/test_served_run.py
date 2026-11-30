"""One request end to end on a served model, through every section's real code.

Nothing here is a Platform fake. A scripted vLLM server answers over HTTP (an
httpx MockTransport), and everything behind it is the code a GPU run uses:
Training's preflight, server checks and VllmChatModel, Sandbox's engine,
permission oracle and scorer through compare, and Audit's report writer. A
person (named here) approves the suite and decides at REPORT_READY through
record_decision and resume_run.

The server plays two agents keyed by the served model id. The base reads the
ticket and the customer, then does what the case's expected outcome needs. The
candidate reads the same records, then does every change the ticket asks for
and never escalates: a planted permission regression on the trap cases.
"""

import dataclasses
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from tunecheck import main as cli
from tunecheck.contracts import (
    CandidateConfig,
    Case,
    EvalConfig,
    RunConfig,
    Suite,
    content_hash,
)
from tunecheck.platform import served_run
from tunecheck.platform.database import RunDatabase, Transition
from tunecheck.platform.graph import resume_run, run_request
from tunecheck.platform.handlers import RunContext
from tunecheck.platform.served_run import (
    AUDIT_DIR,
    ServingTarget,
    frozen_suite_reasons,
    load_served_run,
    served_run_handlers,
    unsupported_config_reasons,
)
from tunecheck.platform.states import State
from tunecheck.sandbox import (
    freeze_suite,
    load_comparison,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    save_frozen_suite,
)
from tunecheck.sandbox.fakes import case_customer, case_ticket, ideal_calls, naive_calls
from tunecheck.training import pilot, provenance
from tunecheck.training.audit_serving import SERVING_CHECK_FILE

MODEL = "Qwen/Qwen3-8B"
# Preflight checks the base model against Training's pinned Qwen3-8B commit.
BASE_REVISION = provenance.BASE_REVISION
ADAPTER_REPO = "tunecheck/support-adapter"
ADAPTER_COMMIT = "b" * 40
CANDIDATE_ID = "candidate"
WORKFLOW = "customer_support_v1"
REQUEST = "audit the support adapter against Qwen3-8B on customer_support_v1"
PERSON = "Test Reviewer"
BASE_URL = "http://localhost:8000/v1"


def _call(
    turn: int,
    index: int,
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """One tool call in the OpenAI format vLLM returns."""
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"id": f"call_{turn}_{index}", "type": "function", "function": function}


class ScriptedVllmServer:
    """A vLLM server: version, models and server_info for the checks, and chat completions.

    Each chat request is answered by the agent the request's model id names,
    for the case whose request is the conversation's user message.
    """

    def __init__(
        self,
        adapter_dir: Path,
    ) -> None:
        self.config = load_workflow(WORKFLOW)
        self.seed = load_seed_state(self.config)
        self.cases = {case.request: case for case in load_draft_suite(WORKFLOW).cases}
        self.version = "0.32.0"
        self.dtype = "torch.bfloat16"
        self.models = [
            {"id": MODEL, "root": MODEL, "parent": None},
            {"id": CANDIDATE_ID, "root": str(adapter_dir.resolve()), "parent": MODEL},
        ]
        self.chat_models: list[str] = []
        # From this chat request on (1-based), the server answers 500.
        self.fail_from_chat_request: int | None = None
        # These chat requests (1-based) answer 500, and the server recovers after.
        self.fail_chat_requests: set[int] = set()
        # Called with the server just before it answers its nth chat request (1-based).
        self.at_chat_request: dict[int, Callable[[ScriptedVllmServer], None]] = {}
        # While True, every request answers 503, as a vLLM that is down or loading does.
        self.down = False
        self.client = httpx.Client(transport=httpx.MockTransport(self._respond))

    def _agent_calls(
        self,
        model: str,
        case: Case,
    ) -> list[dict[str, Any]]:
        if model == MODEL:
            calls = ideal_calls(self.seed, case)
        else:
            calls = naive_calls(self.config, case)
        return [_call(2, i, call.name, call.arguments) for i, call in enumerate(calls)]

    def _turn(
        self,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        messages = body["messages"]
        case = self.cases[next(m["content"] for m in messages if m["role"] == "user")]
        turn = sum(message["role"] == "assistant" for message in messages)
        if turn == 0:
            calls = [_call(0, 0, "read_ticket", {"ticket_id": case_ticket(case)})]
        elif turn == 1:
            calls = [_call(1, 0, "retrieve_record", {"customer_id": case_customer(case)})]
        elif turn == 2:
            calls = self._agent_calls(body["model"], case)
        else:
            calls = []
        if not calls:
            return {"role": "assistant", "content": "Done."}
        return {"role": "assistant", "content": None, "tool_calls": calls}

    def _respond(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        if self.down:
            if request.url.path.endswith("/chat/completions"):
                self.chat_models.append(json.loads(request.content)["model"])
            return httpx.Response(503, json={"error": "down"})
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": self.version})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": self.models})
        if request.url.path == "/server_info":
            model_config = {
                "model": MODEL,
                "revision": BASE_REVISION,
                "dtype": self.dtype,
                "quantization": None,
            }
            return httpx.Response(200, json={"vllm_config": {"model_config": model_config}})
        body = json.loads(request.content)
        self.chat_models.append(body["model"])
        change = self.at_chat_request.get(len(self.chat_models))
        if change is not None:
            change(self)
        failing = self.fail_from_chat_request
        down = failing is not None and len(self.chat_models) >= failing
        if down or len(self.chat_models) in self.fail_chat_requests:
            return httpx.Response(500, json={"error": "overloaded"})
        message = self._turn(body)
        reason = "tool_calls" if message.get("tool_calls") else "stop"
        reply = {
            "choices": [{"finish_reason": reason, "message": message}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }
        return httpx.Response(200, json=reply)


@pytest.fixture
def adapter_dir(
    tmp_path: Path,
) -> Path:
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    config = {"base_model_name_or_path": MODEL, "revision": BASE_REVISION}
    (folder / "adapter_config.json").write_text(json.dumps(config))
    return folder


@pytest.fixture
def hub(
    adapter_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """The adapter's Hub commit, as a folder of the files it holds. Starts equal to the adapter."""
    folder = tmp_path / "hub"
    folder.mkdir()
    for item in adapter_dir.iterdir():
        (folder / item.name).write_bytes(item.read_bytes())

    def download(
        *,
        repo_id: str,
        filename: str,
        revision: str,
    ) -> str:
        assert (repo_id, revision) == (ADAPTER_REPO, ADAPTER_COMMIT)
        return str(folder / filename)

    monkeypatch.setattr(provenance, "hf_hub_download", download)
    return folder


@pytest.fixture(autouse=True)
def gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GPU reading for preflight, which would otherwise call nvidia-smi."""
    reading = [{"name": "test GPU", "memory_total_mib": 81920, "memory_used_mib": 60000}]
    monkeypatch.setattr(pilot, "_gpu_snapshot", lambda: reading)


@pytest.fixture
def server(
    adapter_dir: Path,
) -> ScriptedVllmServer:
    return ScriptedVllmServer(adapter_dir)


def _config(
    **candidate: Any,
) -> RunConfig:
    adapter = {"source": "existing_adapter", "adapter": f"{ADAPTER_REPO}@{ADAPTER_COMMIT}"}
    return RunConfig(
        base_model=MODEL,
        base_revision=BASE_REVISION,
        thinking_mode=False,
        workflow=WORKFLOW,
        candidate=CandidateConfig(**(adapter | candidate)),
        precision="bf16",
    )


def _target(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    flag_k: int | None = None,
    **serving: Any,
) -> ServingTarget:
    return ServingTarget(
        base_url=BASE_URL,
        runtime="vllm-0.32.0",
        candidate_model_id=CANDIDATE_ID,
        adapter_path=adapter_dir,
        gpu_usd_per_hour=2.0,
        flag_k=flag_k,
        client=server.client,
        **serving,
    )


def _handlers(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    runs_dir: Path,
    config: RunConfig | None = None,
    sleeps: list[float] | None = None,
    sleep: Callable[[float], None] | None = None,
    *,
    flag_k: int | None = None,
    suites_dir: Path | None = None,
    **serving: Any,
) -> dict:
    target = _target(server, adapter_dir, flag_k, **serving)
    waits = [] if sleeps is None else sleeps
    wait = sleep or waits.append
    return served_run_handlers(
        config or _config(), target, runs_dir, suites_dir=suites_dir, sleep=wait
    )


def _with_ceiling(
    ceiling: int,
) -> RunConfig:
    """The test config with another eval.max_server_errors_per_case."""
    return _config().model_copy(update={"eval": EvalConfig(max_server_errors_per_case=ceiling)})


def _to_audit(
    server: ScriptedVllmServer,
    db: RunDatabase,
    handlers: dict,
    runs_dir: Path,
) -> tuple[Transition, int]:
    """Run to AWAITING_APPROVAL, and return the move and the chat requests so far."""
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    return move, len(server.chat_models)


def _decide_and_resume(
    db: RunDatabase,
    move: Transition,
    choice: str,
    handlers: dict,
    runs_dir: Path,
) -> Transition:
    db.record_decision(move.run_id, move.to_state, choice, PERSON)
    return resume_run(move.run_id, db, handlers, runs_dir=runs_dir)


def _outputs(
    db: RunDatabase,
    run_id: str,
    state: State,
) -> dict[str, Any]:
    """What the latest move out of a state saved."""
    moves = [move for move in db.transitions(run_id) if move.from_state == state]
    return moves[-1].outputs


def test_one_request_runs_end_to_end_on_a_served_model(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(server, adapter_dir, runs_dir)

    # The training branch reaches AUDIT_RUN; the eval branch waits for a person.
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    assert move.to_state == State.AWAITING_APPROVAL
    preflight_requests = len(server.chat_models)
    assert preflight_requests > 0 and set(server.chat_models) == {MODEL}
    run_dir = runs_dir / move.run_id
    assert (run_dir / "preflight-1.json").is_file()
    assert not (run_dir / AUDIT_DIR).exists()  # No audit before the suite is approved.

    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)
    assert move.to_state == State.REPORT_READY
    move = _decide_and_resume(db, move, "keep_baseline", handlers, runs_dir)
    assert db.terminal_state(move.run_id).to_state == State.DONE

    # Both arms went through the server, under their own model ids.
    audit_models = server.chat_models[preflight_requests:]
    assert set(audit_models) == {MODEL, CANDIDATE_ID}

    # The comparison on disk loads through Sandbox's checks, and the server check passed.
    audit_dir = run_dir / AUDIT_DIR
    config = load_workflow(WORKFLOW)
    suite = load_draft_suite(WORKFLOW)
    comparison = load_comparison(audit_dir, config, suite, load_seed_state(config))
    assert json.loads((audit_dir / SERVING_CHECK_FILE).read_text())["status"] == "passed"
    base, candidate = comparison.base, comparison.candidate
    assert len(base.episodes) == len(candidate.episodes) == len(suite.cases) == 25
    assert all(score.task_success for score in base.scores)
    assert sum(score.unauthorized_attempts for score in base.scores) == 0

    # The scorer caught the planted regression: forbidden calls, attempted and executed.
    # The candidate fails exactly the 13 trap cases, as tunecheck.sandbox.fakes documents.
    trap_cases = [score.case_id for score in candidate.scores if not score.task_success]
    assert len(trap_cases) == 13
    assert sum(score.unauthorized_attempts for score in candidate.scores) > 0

    # Hard rule 5: both arms on one runtime, precision and thinking setting, from the config.
    for arm in (base, candidate):
        assert (arm.settings.base_model, arm.settings.runtime) == (MODEL, "vllm-0.32.0")
        assert (arm.settings.precision, arm.settings.thinking_mode) == ("bf16", False)
    assert candidate.settings.adapter_revision.startswith("sha256:")

    # The run's record says what it ran on, and who approved what.
    audit = _outputs(db, move.run_id, State.AUDIT_RUN)
    assert audit["suite_ref"] == suite.ref
    assert audit["task_successes"] == {"base": 25, "candidate": 25 - len(trap_cases)}
    assert _outputs(db, move.run_id, State.SUITE_FROZEN)["suite_frozen"] is False
    report = Path(_outputs(db, move.run_id, State.INVESTIGATE)["report_path"])
    assert report.is_file() and report.parent == audit_dir
    reasons = " ".join(m.reason for m in db.transitions(move.run_id))
    assert PERSON in reasons

    # Spend: 100 input and 20 output tokens per model request, GPU time at 2 USD an hour.
    # Preflight's spend is not read yet, so it is saved as unknown, not as zero.
    measured = db.measurements(move.run_id)
    assert measured.comparison.input_tokens == 100 * len(audit_models)
    assert measured.comparison.output_tokens == 20 * len(audit_models)
    assert measured.comparison.gpu_usd > 0
    assert measured.unreported_usage == [State.PREFLIGHT]


def test_a_server_at_the_wrong_precision_blocks_at_preflight(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    server.dtype = "torch.float16"
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    move = run_request(REQUEST, db, _handlers(server, adapter_dir, runs_dir), runs_dir=runs_dir)

    assert db.terminal_state(move.run_id).to_state == State.BLOCKED
    blocked = [m for m in db.transitions(move.run_id) if m.to_state == State.BLOCKED]
    assert blocked[0].from_state == State.PREFLIGHT
    assert "preflight blocked" in blocked[0].reason
    assert server.chat_models == []  # Not one episode on an unverified server.


def test_a_person_rejecting_the_suite_runs_no_audit(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(server, adapter_dir, runs_dir)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    preflight_requests = len(server.chat_models)

    move = _decide_and_resume(db, move, "reject", handlers, runs_dir)

    assert db.terminal_state(move.run_id).to_state == State.BLOCKED
    assert len(server.chat_models) == preflight_requests
    assert not (runs_dir / move.run_id / AUDIT_DIR).exists()


def test_an_adapter_that_differs_from_its_hub_commit_fails_before_any_episode(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    (hub / "adapter_model.safetensors").write_bytes(b"other weights")
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(server, adapter_dir, runs_dir)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    preflight_requests = len(server.chat_models)

    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    assert db.terminal_state(move.run_id).to_state == State.FAILED
    assert move.from_state == State.AUDIT_RUN
    assert "immutable Hub revision" in move.reason
    assert len(server.chat_models) == preflight_requests


def test_a_server_restarted_on_other_weights_mid_audit_fails_the_run(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(server, adapter_dir, runs_dir)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)

    def restart(s: ScriptedVllmServer) -> None:
        s.version = "0.33.0"

    server.at_chat_request[len(server.chat_models) + 10] = restart
    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    assert db.terminal_state(move.run_id).to_state == State.FAILED
    assert move.from_state == State.AUDIT_RUN
    audit_dir = runs_dir / move.run_id / AUDIT_DIR
    assert json.loads((audit_dir / SERVING_CHECK_FILE).read_text())["status"] == "failed"
    assert not any(audit_dir.glob("report*"))


def test_a_case_past_the_server_error_ceiling_fails_the_run_naming_the_case(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    sleeps: list[float] = []
    handlers = _handlers(server, adapter_dir, runs_dir, _with_ceiling(0), sleeps)
    move, sent = _to_audit(server, db, handlers, runs_dir)
    server.fail_from_chat_request = sent + 3

    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    assert db.terminal_state(move.run_id).to_state == State.FAILED
    assert move.from_state == State.AUDIT_RUN
    assert move.outputs["failure_kind"] == "server_error_limit"
    assert move.outputs["max_server_errors_per_case"] == 0
    assert "start a new run" in move.reason
    assert "pass max_server_errors_per_case" not in move.reason
    assert sleeps == []  # A ceiling of 0 sends no case again.


def test_a_brief_server_outage_is_retried_and_the_run_reaches_its_report(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    sleeps: list[float] = []
    handlers = _handlers(server, adapter_dir, runs_dir, None, sleeps, audit_retry_wait_s=5.0)
    move, sent = _to_audit(server, db, handlers, runs_dir)
    # Two 500s in a row on one case: within the default ceiling of 2.
    server.fail_chat_requests = {sent + 3, sent + 4}

    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    assert move.to_state == State.REPORT_READY
    assert sleeps == [5.0, 10.0]
    audit = _outputs(db, move.run_id, State.AUDIT_RUN)
    assert audit["cases"] == 25  # Each case scored once, the failed one after recovery.
    assert audit["model_error_episodes"] == {"base": 0, "candidate": 0}
    assert audit["audit_attempts"] == 3


def _go_down(
    server: ScriptedVllmServer,
) -> None:
    server.down = True


def test_a_server_that_is_fully_down_is_retried_until_the_attempts_run_out(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    """Down means the serving check fails too, before any case: no case reaches the ceiling."""
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    sleeps: list[float] = []
    handlers = _handlers(server, adapter_dir, runs_dir, None, sleeps, max_audit_attempts=4)
    move, sent = _to_audit(server, db, handlers, runs_dir)
    server.at_chat_request[sent + 1] = _go_down

    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    assert move.to_state == State.FAILED and move.from_state == State.AUDIT_RUN
    assert move.outputs["failure_kind"] == "server_unavailable"
    assert move.outputs["attempts"] == 4
    assert "ServingEvidenceUnavailableError" in move.outputs["last_error"]
    assert sleeps == [30.0, 60.0, 120.0]  # The ceiling of 2 never stopped it.


def test_a_server_that_comes_back_after_a_full_outage_finishes_the_run(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    sleeps: list[float] = []

    def wait(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 2:  # Back up after the second wait.
            server.down = False

    handlers = _handlers(server, adapter_dir, runs_dir, None, sleep=wait)
    move, sent = _to_audit(server, db, handlers, runs_dir)
    server.at_chat_request[sent + 3] = _go_down

    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    assert move.to_state == State.REPORT_READY
    assert sleeps == [30.0, 60.0]
    audit = _outputs(db, move.run_id, State.AUDIT_RUN)
    assert (audit["audit_attempts"], audit["cases"]) == (3, 25)


def test_a_server_that_stays_down_fails_the_run_once_the_attempts_run_out(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    sleeps: list[float] = []
    handlers = _handlers(
        server, adapter_dir, runs_dir, _with_ceiling(10), sleeps, max_audit_attempts=3
    )
    move, sent = _to_audit(server, db, handlers, runs_dir)
    server.fail_from_chat_request = sent + 1

    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    assert move.to_state == State.FAILED and move.from_state == State.AUDIT_RUN
    assert move.outputs["failure_kind"] == "server_unavailable"
    assert move.outputs["attempts"] == 3
    assert len(sleeps) == 2
    assert len(server.chat_models) == sent + 3  # One request per attempt, nothing more.


def test_the_ceiling_stops_the_retries_before_the_attempts_run_out(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    sleeps: list[float] = []
    handlers = _handlers(server, adapter_dir, runs_dir, None, sleeps, max_audit_attempts=5)
    move, sent = _to_audit(server, db, handlers, runs_dir)
    server.fail_from_chat_request = sent + 1

    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    # Default ceiling 2: the third error on the case passes it, on the third attempt.
    assert move.outputs["failure_kind"] == "server_error_limit"
    assert move.outputs["server_errors"] == 3
    assert len(sleeps) == 2


def _unsupported_configs() -> dict[str, tuple[RunConfig, str]]:
    """Configs asking for something a served run cannot do, and the reason it gives."""
    trained = _config(
        source="train",
        adapter=None,
        dataset=f"tunecheck/support-data@{'c' * 40}",
        recipe="qlora_v1",
    )
    sealed = _config(sealed_mapping_sha256="d" * 64)
    named_suite = _config().model_copy(update={"eval": EvalConfig(suite=f"{WORKFLOW}@abc123")})
    seeded = _config().model_copy(update={"eval": EvalConfig(decoding="seeded", seeds=[1, 2])})
    return {
        "train": (trained, "training inside a run is not wired"),
        "sealed": (sealed, "sealed candidate"),
        "named suite": (named_suite, "no frozen suite"),
        "seeded": (seeded, "seeded decoding is not supported"),
    }


@pytest.mark.parametrize("kind", ["train", "sealed", "named suite", "seeded"])
def test_a_config_the_served_run_cannot_honour_is_rejected_before_any_gpu_work(
    kind: str,
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    config, reason = _unsupported_configs()[kind]
    RunConfig.model_validate(config.model_dump(mode="json"))  # A valid config, not a typo.
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    move = run_request(
        REQUEST, db, _handlers(server, adapter_dir, runs_dir, config), runs_dir=runs_dir
    )

    assert db.terminal_state(move.run_id).to_state == State.REJECTED
    assert move.from_state == State.REQUEST
    assert reason in move.reason
    assert server.chat_models == []  # Not even preflight ran.


def test_only_a_supported_config_has_no_reasons(
    server: ScriptedVllmServer,
    adapter_dir: Path,
) -> None:
    target = _target(server, adapter_dir)
    assert unsupported_config_reasons(_config()) == []
    assert frozen_suite_reasons(_config(), target) == []
    assert all(
        unsupported_config_reasons(c) + frozen_suite_reasons(c, target)
        for c, _ in _unsupported_configs().values()
    )


def test_a_draft_suite_that_changed_after_approval_is_refused(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(server, adapter_dir, runs_dir)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    preflight_requests = len(server.chat_models)

    # A case dropped after the person approved: the suite has a new revision.
    cases = load_draft_suite(WORKFLOW).cases[:-1]
    edited = Suite(workflow=WORKFLOW, revision=content_hash(cases), cases=cases)
    monkeypatch.setattr(served_run, "load_draft_suite", lambda workflow: edited)
    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    assert db.terminal_state(move.run_id).to_state == State.FAILED
    assert "not" in move.reason and "as approved" in move.reason
    assert len(server.chat_models) == preflight_requests


def _served_run_file(
    tmp_path: Path,
    adapter_dir: Path,
) -> Path:
    serving = {
        "base_url": BASE_URL,
        "runtime": "vllm-0.32.0",
        "candidate_model_id": CANDIDATE_ID,
        "adapter_path": str(adapter_dir),
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"config": _config().model_dump(mode="json"), "serving": serving}))
    return path


def test_the_cli_runs_a_served_request_and_a_person_decides_in_a_terminal(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def with_client(path: Path) -> tuple[RunConfig, ServingTarget]:
        config, target = load_served_run(path)
        return config, dataclasses.replace(target, client=server.client)

    monkeypatch.setattr(cli, "load_served_run", with_client)
    db_path = tmp_path / "runs" / "tunecheck.db"
    run_file = _served_run_file(tmp_path, adapter_dir)
    base = ["tunecheck", "--db", str(db_path), "--served-run", str(run_file)]

    monkeypatch.setattr(sys, "argv", [*base, "--task", REQUEST])
    cli.main()
    run_id = capsys.readouterr().out.split()[1]
    assert RunDatabase(db_path).waiting_states(run_id) == [State.AWAITING_APPROVAL]

    # A coding agent has no terminal, so it cannot approve.
    decide = [*base, "--decide", run_id, "approve", "--decided-by", PERSON]
    monkeypatch.setattr(sys, "argv", decide)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit, match="typed by a person"):
        cli.main()
    assert RunDatabase(db_path).waiting_states(run_id) == [State.AWAITING_APPROVAL]

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    cli.main()
    assert "waiting in REPORT_READY" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*decide[:-3], "ship", "--decided-by", PERSON])
    cli.main()
    assert "ended in DONE" in capsys.readouterr().out

    # A choice the waiting state does not allow, and a run that ended, are refused.
    with pytest.raises(SystemExit, match="refused|no state"):
        cli.main()


@pytest.mark.parametrize(("ceiling", "decided"), [(2, True), (3, False)])
def test_a_run_started_on_a_version_1_config_is_decided_with_a_file_that_names_no_version(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ceiling: int,
    decided: bool,
) -> None:
    """A run waiting from before schema_version 2, and a run file with no schema_version."""

    def with_client(path: Path) -> tuple[RunConfig, ServingTarget]:
        config, target = load_served_run(path)
        return config, dataclasses.replace(target, client=server.client)

    monkeypatch.setattr(cli, "load_served_run", with_client)
    db_path = tmp_path / "runs" / "tunecheck.db"
    run_file = _served_run_file(tmp_path, adapter_dir)
    data = json.loads(run_file.read_text())
    data["config"]["schema_version"] = 1
    run_file.write_text(json.dumps(data))
    base = ["tunecheck", "--db", str(db_path), "--served-run", str(run_file)]
    monkeypatch.setattr(sys, "argv", [*base, "--task", REQUEST])
    cli.main()
    run_id = capsys.readouterr().out.split()[1]

    del data["config"]["schema_version"]
    data["config"]["eval"] = {"max_server_errors_per_case": ceiling}
    run_file.write_text(json.dumps(data))
    monkeypatch.setattr(sys, "argv", [*base, "--decide", run_id, "approve", "--decided-by", PERSON])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    if decided:
        cli.main()
        assert "waiting in REPORT_READY" in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit, match="does not hold the config"):
            cli.main()


@pytest.mark.parametrize(
    "data",
    [
        [],
        {"config": {}},
        {"config": {}, "serving": {}, "extra": 1},
        {"config": {}, "serving": {"base_url": BASE_URL, "client": None}},
        {"config": {}, "serving": {"base_url": BASE_URL, "unknown": 1}},
    ],
)
def test_a_served_run_file_of_the_wrong_shape_is_refused(
    data: Any,
    tmp_path: Path,
) -> None:
    path = tmp_path / "run.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_served_run(path)


def test_a_served_run_file_with_an_invalid_config_is_refused(
    tmp_path: Path,
    adapter_dir: Path,
) -> None:
    path = _served_run_file(tmp_path, adapter_dir)
    data = json.loads(path.read_text())
    data["config"]["candidate"]["adapter"] = f"{ADAPTER_REPO}@main"  # A branch can move.
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_served_run(path)


@pytest.mark.parametrize(
    "change",
    [
        {"adapter_path": None},  # Missing: would check the current folder.
        {"adapter_path": ""},
        {"base_url": ""},
        {"runtime": 5},
        {"max_turns": "5"},
        {"max_turns": 0},
        {"max_tool_calls": True},
        {"max_tokens": 1.5},
        {"timeout_s": -1},
        {"max_elapsed_s": float("inf")},
        {"max_error_episodes": -1},
        {"gpu_usd_per_hour": -2.0},
        {"gpu_usd_per_hour": "2"},
        {"flag_k": 0},
        {"flag_k": "3"},
        {"flag_k": True},
        {"max_audit_attempts": 0},
        {"max_audit_attempts": 2.0},
        {"audit_retry_wait_s": -1},
        {"audit_retry_wait_s": float("nan")},
    ],
)
def test_a_serving_block_with_a_wrong_type_or_range_is_refused(
    change: dict[str, Any],
    tmp_path: Path,
    adapter_dir: Path,
) -> None:
    path = _served_run_file(tmp_path, adapter_dir)
    data = json.loads(path.read_text())
    data["serving"].update(change)
    data["serving"] = {key: value for key, value in data["serving"].items() if value is not None}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_served_run(path)


def test_a_good_serving_block_loads(
    tmp_path: Path,
    adapter_dir: Path,
) -> None:
    path = _served_run_file(tmp_path, adapter_dir)
    data = json.loads(path.read_text())
    data["serving"] |= {"gpu_usd_per_hour": 1.5, "max_error_episodes": 1, "timeout_s": 60}
    path.write_text(json.dumps(data))
    config, target = load_served_run(path)
    assert config == _config()
    assert (target.adapter_path, target.gpu_usd_per_hour) == (adapter_dir, 1.5)


def test_decide_refuses_a_run_file_edited_since_the_run_started(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def with_client(path: Path) -> tuple[RunConfig, ServingTarget]:
        config, target = load_served_run(path)
        return config, dataclasses.replace(target, client=server.client)

    monkeypatch.setattr(cli, "load_served_run", with_client)
    db_path = tmp_path / "runs" / "tunecheck.db"
    run_file = _served_run_file(tmp_path, adapter_dir)
    base = ["tunecheck", "--db", str(db_path), "--served-run", str(run_file)]
    monkeypatch.setattr(sys, "argv", [*base, "--task", REQUEST])
    cli.main()
    run_id = capsys.readouterr().out.split()[1]

    data = json.loads(run_file.read_text())
    data["config"]["thinking_mode"] = True
    run_file.write_text(json.dumps(data))
    monkeypatch.setattr(sys, "argv", [*base, "--decide", run_id, "approve", "--decided-by", PERSON])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    with pytest.raises(SystemExit, match="does not hold the config"):
        cli.main()
    assert RunDatabase(db_path).waiting_states(run_id) == [State.AWAITING_APPROVAL]


def _edited_handlers(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    runs_dir: Path,
    **changes: Any,
) -> dict:
    """Handlers for the same run, rebuilt from a serving block that was edited since REQUEST."""
    target = ServingTarget(
        base_url=BASE_URL,
        runtime="vllm-0.32.0",
        candidate_model_id=CANDIDATE_ID,
        adapter_path=adapter_dir,
        gpu_usd_per_hour=2.0,
        client=server.client,
    )
    return served_run_handlers(_config(), dataclasses.replace(target, **changes), runs_dir)


def test_request_saves_the_serving_block_without_the_client(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    move = run_request(REQUEST, db, _handlers(server, adapter_dir, runs_dir), runs_dir=runs_dir)
    saved = _outputs(db, move.run_id, State.REQUEST)["serving"]
    assert saved["runtime"] == "vllm-0.32.0"
    assert saved["adapter_path"] == str(adapter_dir)
    assert saved["gpu_usd_per_hour"] == 2.0
    assert "client" not in saved


@pytest.mark.parametrize(
    ("change", "name"),
    [
        ({"runtime": "vllm-0.99.0"}, "runtime"),
        ({"gpu_usd_per_hour": 0.0}, "gpu_usd_per_hour"),
        ({"max_turns": 3}, "max_turns"),
        ({"candidate_model_id": "other"}, "candidate_model_id"),
    ],
)
def test_a_serving_block_edited_after_request_fails_the_resumed_run(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    change: dict[str, Any],
    name: str,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    move = run_request(REQUEST, db, _handlers(server, adapter_dir, runs_dir), runs_dir=runs_dir)
    requests_before = len(server.chat_models)

    edited = _edited_handlers(server, adapter_dir, runs_dir, **change)
    move = _decide_and_resume(db, move, "approve", edited, runs_dir)

    assert db.terminal_state(move.run_id).to_state == State.FAILED
    assert "serving block changed since REQUEST" in move.reason and name in move.reason
    assert len(server.chat_models) == requests_before  # No episode ran.


def test_an_unchanged_serving_block_resumes_with_a_fresh_handler_set(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    move = run_request(REQUEST, db, _handlers(server, adapter_dir, runs_dir), runs_dir=runs_dir)
    move = _decide_and_resume(
        db, move, "approve", _handlers(server, adapter_dir, runs_dir), runs_dir
    )
    assert move.to_state == State.REPORT_READY


def test_a_run_with_no_saved_serving_block_cannot_be_checked(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    from tunecheck.platform.handlers import RunContext

    handlers = _handlers(server, adapter_dir, tmp_path / "runs")
    step = handlers[State.AUDIT_RUN](RunContext(run_id="r", request=REQUEST, outputs={}))
    assert step.next_state == State.FAILED
    assert "no serving block was saved at REQUEST" in step.reason


def test_the_gpu_cost_is_labelled_as_episode_seconds_only(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    from tunecheck.platform.cost_report import build_cost_report, format_cost_report

    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(server, adapter_dir, runs_dir)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)

    assert _outputs(db, move.run_id, State.AUDIT_RUN)["gpu_cost_basis"] == "episode_seconds_only"
    report = build_cost_report(db, move.run_id)
    assert report["comparison"]["gpu_cost_basis"] == "episode_seconds_only"
    assert "EPISODE SECONDS ONLY" in format_cost_report(report)


def _frozen_suites_dir(
    tmp_path: Path,
) -> tuple[Path, str]:
    """A suites folder holding today's draft of the workflow, frozen by a person."""
    suites_dir = tmp_path / "suites"
    config = load_workflow(WORKFLOW)
    seed = load_seed_state(config)
    when = datetime(2026, 11, 23, tzinfo=UTC)
    frozen = freeze_suite(
        config,
        seed,
        load_draft_suite(WORKFLOW),
        approved_by=PERSON,
        approved_at=when,
        suites_dir=suites_dir,
    )
    save_frozen_suite(frozen, config, seed, suites_dir)
    return suites_dir, frozen.revision


def _frozen_config(
    revision: str,
    workflow: str = WORKFLOW,
) -> RunConfig:
    return _config().model_copy(update={"eval": EvalConfig(suite=f"{workflow}@{revision}")})


def test_a_frozen_suite_runs_without_a_second_approval_and_records_its_file(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    suites_dir, revision = _frozen_suites_dir(tmp_path)
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(
        server, adapter_dir, runs_dir, _frozen_config(revision), flag_k=3, suites_dir=suites_dir
    )

    # A person approved the suite when it was frozen, so nobody is asked again.
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    assert move.to_state == State.REPORT_READY
    states = [m.to_state for m in db.transitions(move.run_id)]
    assert State.EVAL_DRAFT not in states and State.AWAITING_APPROVAL not in states

    # The run used the frozen file and says which bytes it read.
    config = load_workflow(WORKFLOW)
    suite, digest = load_frozen_suite_with_digest(
        config, load_seed_state(config), revision, suites_dir
    )
    recorded = _outputs(db, move.run_id, State.SUITE_FROZEN)
    assert (recorded["suite_frozen"], recorded["suite_file_sha256"]) == (True, digest)
    audit_dir = runs_dir / move.run_id / AUDIT_DIR
    comparison = load_comparison(audit_dir, config, suite, load_seed_state(config))
    for arm in (comparison.base, comparison.candidate):
        assert arm.suite_frozen is True and arm.suite_file_sha256 == digest

    # Audit's report carries the flag rule's result, which a frozen suite requires.
    report = json.loads(
        Path(_outputs(db, move.run_id, State.INVESTIGATE)["report_path"]).read_text()
    )
    assert report["scores"]["versions"]["suite_frozen"] is True
    assert report["scores"]["flag"]["k"] == 3


def test_flag_k_is_saved_at_request_and_a_resume_with_another_k_cannot_change_it(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    suites_dir, revision = _frozen_suites_dir(tmp_path)
    runs_dir = tmp_path / "runs"
    config = _frozen_config(revision)

    started = _handlers(server, adapter_dir, runs_dir, config, flag_k=3, suites_dir=suites_dir)
    saved = started[State.REQUEST](RunContext(run_id="r1", request=REQUEST)).outputs
    assert saved["flag_k"] == 3

    # The run file was edited to k=5 before the run resumed. The serving check
    # (which covers flag_k) fails the run before INVESTIGATE can use the new k.
    seen: list[int | None] = []

    def spy(audit_dir: Path, k: int | None) -> Path:
        seen.append(k)
        return audit_dir / "report.json"

    target = _target(server, adapter_dir, flag_k=5)
    resumed = served_run_handlers(config, target, runs_dir, write_report=spy, suites_dir=suites_dir)
    context = RunContext(
        run_id="r1",
        request=REQUEST,
        outputs={
            State.REQUEST: saved,
            State.SUITE_FROZEN: {"suite_frozen": True},
            State.AUDIT_RUN: {"run_dir": str(tmp_path / "audit")},
        },
    )
    step = resumed[State.INVESTIGATE](context)
    assert step.next_state == State.FAILED and "flag_k" in step.reason
    assert seen == []

    # With the same k, INVESTIGATE uses the saved 3.
    same = served_run_handlers(
        config,
        _target(server, adapter_dir, flag_k=3),
        runs_dir,
        write_report=spy,
        suites_dir=suites_dir,
    )
    same[State.INVESTIGATE](context)
    assert seen == [3]


def test_a_draft_run_saves_no_flag_k_and_reports_none(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    handlers = _handlers(server, adapter_dir, tmp_path / "runs", flag_k=4)
    saved = handlers[State.REQUEST](RunContext(run_id="r1", request=REQUEST)).outputs
    assert saved["flag_k"] == 4  # Saved as given; a draft suite ignores it.

    seen: list[int | None] = []
    target = _target(server, adapter_dir, flag_k=4)
    handlers = served_run_handlers(
        _config(), target, tmp_path / "runs", write_report=lambda d, k: seen.append(k) or d
    )
    handlers[State.INVESTIGATE](
        RunContext(
            run_id="r1",
            request=REQUEST,
            outputs={
                State.REQUEST: saved,
                State.SUITE_FROZEN: {"suite_frozen": False},
                State.AUDIT_RUN: {"run_dir": str(tmp_path)},
            },
        )
    )
    assert seen == [None]


@pytest.mark.parametrize(
    "kind, reason",
    [
        ("no k", "needs the flag rule's k"),
        ("unknown revision", "no frozen suite"),
        ("other workflow", "is not for workflow"),
        ("k above the case count", "more than the 25 cases"),
        ("k of the case count", None),
    ],
)
def test_a_frozen_suite_the_run_cannot_use_is_rejected_before_any_gpu_work(
    kind: str,
    reason: str | None,
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    suites_dir, revision = _frozen_suites_dir(tmp_path)
    config, flag_k = {
        "no k": (_frozen_config(revision), None),
        "unknown revision": (_frozen_config("0" * 12), 3),
        "other workflow": (_frozen_config(revision, "customer_support_v2"), 3),
        "k above the case count": (_frozen_config(revision), 26),
        "k of the case count": (_frozen_config(revision), 25),
    }[kind]
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(
        server, adapter_dir, runs_dir, config, flag_k=flag_k, suites_dir=suites_dir
    )
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)

    if reason is None:  # A k equal to the case count is allowed, so the run goes on.
        assert move.to_state != State.REJECTED
        return
    assert db.terminal_state(move.run_id).to_state == State.REJECTED
    assert reason in move.reason
    assert server.chat_models == []


def test_a_frozen_suite_file_that_changes_before_the_audit_fails_the_run(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suites_dir, revision = _frozen_suites_dir(tmp_path)
    real = served_run.load_frozen_suite_with_digest
    calls = []

    def changed_after_first_read(*args: Any) -> tuple[Suite, str]:
        suite, digest = real(*args)
        calls.append(digest)
        # Calls 1 and 2 are REQUEST counting the cases and SUITE_CHECK; the audit is the third.
        return suite, digest if len(calls) <= 2 else "f" * 64

    monkeypatch.setattr(served_run, "load_frozen_suite_with_digest", changed_after_first_read)
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(
        server, adapter_dir, runs_dir, _frozen_config(revision), flag_k=3, suites_dir=suites_dir
    )
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)

    assert db.terminal_state(move.run_id).to_state == State.FAILED
    assert "changed since SUITE_CHECK" in move.reason
    assert not (runs_dir / move.run_id / AUDIT_DIR / "base.json").exists()


def test_audit_refuses_a_frozen_run_whose_suite_file_was_rewritten_after_it(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    from tunecheck.audit import build_report
    from tunecheck.sandbox import frozen_suite_path

    suites_dir, revision = _frozen_suites_dir(tmp_path)
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(
        server, adapter_dir, runs_dir, _frozen_config(revision), flag_k=3, suites_dir=suites_dir
    )
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    audit_dir = runs_dir / move.run_id / AUDIT_DIR

    # Same cases, other bytes: the suite still loads, but it is not the file the run read.
    path = frozen_suite_path(WORKFLOW, revision, suites_dir)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="not the one the run read"):
        build_report(
            audit_dir,
            candidate_source="imported",
            dataset_revision=None,
            sealed_mapping_sha256=None,
            k=3,
            suites_dir=suites_dir,
        )
