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
import sqlite3
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from tunecheck import main as cli
from tunecheck.agent_model.config import REQUIRED as _AGENT_REQUIRED
from tunecheck.agent_model.config import env_name
from tunecheck.audit import (
    AUDIT_RUN_FILE,
    AuditorServerError,
    AuditorTurn,
    load_audit_run,
    load_report,
    openai_auditor,
)
from tunecheck.contracts import (
    CandidateConfig,
    Case,
    EvalConfig,
    RunConfig,
    Suite,
    content_hash,
)
from tunecheck.platform import mcp_server, served_run
from tunecheck.platform.cost_report import build_cost_report, format_cost_report
from tunecheck.platform.database import RunDatabase, Transition, Usage
from tunecheck.platform.graph import resume_run, run_request
from tunecheck.platform.handlers import RunContext
from tunecheck.platform.install_skill import SKILL_FILE
from tunecheck.platform.served_run import (
    AUDIT_DIR,
    AUDITOR_MAX_TOKENS,
    DRAFT_SUITE_FILE,
    EVAL_DRAFT_DIR,
    AgentsTarget,
    ServingTarget,
    frozen_suite_reasons,
    load_agents_target,
    load_served_run,
    read_draft,
    served_run_handlers,
    unsupported_config_reasons,
)
from tunecheck.platform.states import State
from tunecheck.sandbox import (
    BuilderCall,
    BuilderTurn,
    case_kind,
    freeze_suite,
    load_comparison,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    save_frozen_suite,
    workflow_suites,
)
from tunecheck.sandbox.fakes import case_customer, case_ticket, ideal_calls, naive_calls
from tunecheck.training import PreflightResult, pilot, provenance
from tunecheck.training import preflight as training_preflight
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
    # Preflight's requests count too (cost report version 7), so nothing is unknown.
    measured = db.measurements(move.run_id)
    assert measured.comparison.input_tokens == 100 * len(server.chat_models)
    assert measured.comparison.output_tokens == 20 * len(server.chat_models)
    preflight = measured.by_state[State.PREFLIGHT].totals
    assert preflight.input_tokens == 100 * preflight_requests
    assert preflight.output_tokens == 20 * preflight_requests
    assert preflight.gpu_usd > 0 and measured.comparison.gpu_usd > preflight.gpu_usd
    assert measured.unreported_usage == []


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


# The auditor agent on the agents' model (decision 0009): every call logged


AGENT_NAME = "google/gemma-4-e4b-it@abc123, bf16"


class _TalkingAuditor:
    """An auditor model that only talks and never submits, so the audit stops at its turn limit.

    It raises the error it is given on that call number (1-based), like a server going down.
    """

    name = AGENT_NAME

    def __init__(self, fail_on: int | None = None) -> None:
        self.fail_on = fail_on
        self.calls = 0

    def respond(self, messages: Any, tools: Any) -> AuditorTurn:
        self.calls += 1
        if self.calls == self.fail_on:
            raise AuditorServerError("HTTP 503: the agents' server is down")
        return AuditorTurn(text="Let me think about it.", input_tokens=200, output_tokens=30)


def _agent_handlers(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    runs_dir: Path,
    db: RunDatabase,
    auditor: _TalkingAuditor,
    rate: float | None = 3600.0,
) -> dict:
    target = ServingTarget(
        base_url=BASE_URL,
        runtime="vllm-0.32.0",
        candidate_model_id=CANDIDATE_ID,
        adapter_path=adapter_dir,
        gpu_usd_per_hour=2.0,
        client=server.client,
    )
    agents = AgentsTarget(
        instance="agents-vm",
        gpu_usd_per_hour=rate,
        auditor_max_steps=3,
        auditor_max_tokens=10_000,
        auditor_model=lambda: auditor,
    )
    return served_run_handlers(
        _config(),
        target,
        runs_dir,
        sleep=lambda _: None,
        agents=agents,
    )


def _to_report(
    db: RunDatabase,
    handlers: dict,
    runs_dir: Path,
) -> Transition:
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    return _decide_and_resume(db, move, "approve", handlers, runs_dir)


def test_the_auditor_agent_writes_the_report_and_every_call_is_logged_with_its_spend(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    auditor = _TalkingAuditor()
    move = _to_report(db, _agent_handlers(server, adapter_dir, runs_dir, db, auditor), runs_dir)
    assert move.to_state is State.REPORT_READY

    calls = db.agent_calls(move.run_id)
    assert len(calls) == auditor.calls == 3  # The turn limit: nothing dropped or doubled.
    for call in calls:
        assert (call.state, call.agent, call.model) == (State.INVESTIGATE, "auditor", AGENT_NAME)
        assert (call.instance, call.input_tokens, call.output_tokens) == ("agents-vm", 200, 30)
        assert call.error is None and call.seconds >= 0

    # The log agrees with Audit's own record of the audit.
    audit_dir = runs_dir / move.run_id / AUDIT_DIR
    record = load_audit_run(audit_dir)
    assert record.auditor == "model" and not record.completed
    assert (record.steps, record.input_tokens, record.output_tokens) == (3, 600, 90)
    out = _outputs(db, move.run_id, State.INVESTIGATE)
    assert out["agent_calls"] == 3 and out["agents_instance"] == "agents-vm"
    assert out["auditor_completed"] is False and "turn limit" in out["auditor_stop_reason"]
    assert "stopped" in move.reason

    # INVESTIGATE's spend: the calls' tokens, and their seconds at 3600 USD an hour.
    [row] = [r for r in _handler_rows(db, move.run_id) if r[0] == "INVESTIGATE"]
    reported, gpu_usd, input_tokens, output_tokens = row[1:]
    assert (reported, input_tokens, output_tokens) == (1, 600, 90)
    assert gpu_usd == pytest.approx(sum(call.seconds for call in calls))
    assert State.INVESTIGATE not in db.measurements(move.run_id).unreported_usage

    # The cost report (version 6) shows the same calls, by state.
    report = build_cost_report(db, move.run_id)
    total = report["agent_calls"]["total"]
    assert (total["calls"], total["failed"], total["input_tokens"], total["output_tokens"]) == (
        3,
        0,
        600,
        90,
    )
    assert total["models"] == [AGENT_NAME] and total["instances"] == ["agents-vm"]
    assert list(report["agent_calls"]["by_state"]) == ["INVESTIGATE"]
    assert total["unpriced"] == 0  # INVESTIGATE's handler run saved, so every call is priced.
    text = format_cost_report(report)
    assert "agent calls: 3 (0 failed, 0 unpriced)" in text and AGENT_NAME in text
    assert "agent calls by state (state, calls, failed, unpriced, seconds, tokens in/out):" in text
    # Which auditor ran, so benchmarks never pool this run with a fake-auditor one.
    assert report["auditor"] == {
        "kind": "agents' model",
        "model": AGENT_NAME,  # The configured model, not the audit record's auditor_model.
        "max_steps": out["auditor_max_steps"],
        "max_tokens": out["auditor_max_tokens"],
        "instance": out["agents_instance"],  # Version 8 (#193): where the agents ran,
        "gpu_usd_per_hour": out["agents_gpu_usd_per_hour"],  # and their seconds' price.
    }
    assert out["agents_instance"] == "agents-vm"
    assert isinstance(out["auditor_max_steps"], int)


def _handler_rows(db: RunDatabase, run_id: str) -> list[tuple]:
    with sqlite3.connect(db.path) as conn:
        return conn.execute(
            "SELECT state, usage_reported, gpu_usd, input_tokens, output_tokens"
            " FROM handler_runs WHERE run_id = ?",
            (run_id,),
        ).fetchall()


def test_the_agents_spend_is_unknown_when_the_instance_rate_is_unknown(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _agent_handlers(server, adapter_dir, runs_dir, db, _TalkingAuditor(), rate=None)
    move = _to_report(db, handlers, runs_dir)
    assert len(db.agent_calls(move.run_id)) == 3  # Still logged.
    assert State.INVESTIGATE in db.measurements(move.run_id).unreported_usage


def test_an_agents_server_error_fails_the_run_and_keeps_every_call_it_made(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _agent_handlers(server, adapter_dir, runs_dir, db, _TalkingAuditor(fail_on=2))
    move = _to_report(db, handlers, runs_dir)
    assert move.to_state is State.FAILED
    assert "AuditorServerError" in move.reason
    first, second = db.agent_calls(move.run_id)
    assert first.error is None and first.input_tokens == 200
    assert second.error == "AuditorServerError: HTTP 503: the agents' server is down"
    assert (second.input_tokens, second.output_tokens) == (None, None)
    # The crash left INVESTIGATE's spend unknown, not zero.
    assert State.INVESTIGATE in db.measurements(move.run_id).unreported_usage
    # The cost report counts the failed call, and its unknown tokens stay unknown.
    total = build_cost_report(db, move.run_id)["agent_calls"]["total"]
    assert (total["calls"], total["failed"]) == (2, 1)
    assert (total["input_tokens"], total["output_tokens"]) == (None, None)


def test_without_an_agents_block_the_fake_auditor_runs_and_no_call_is_logged(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    move = _to_report(db, _handlers(server, adapter_dir, runs_dir), runs_dir)
    assert move.to_state is State.REPORT_READY
    assert db.agent_calls(move.run_id) == []
    assert load_audit_run(runs_dir / move.run_id / AUDIT_DIR).auditor == "fake"


def test_an_agent_audit_with_no_call_log_is_refused_rather_than_left_unlogged(
    server: ScriptedVllmServer, adapter_dir: Path, tmp_path: Path
) -> None:
    # The graph always binds record_agent_call; a hand-built RunContext has none.
    db = RunDatabase(tmp_path / "runs.db")
    auditor = _TalkingAuditor()
    handlers = _agent_handlers(server, adapter_dir, tmp_path / "runs", db, auditor)
    saved = handlers[State.REQUEST](RunContext("r", REQUEST, {})).outputs
    outputs = {State.REQUEST: saved, State.AUDIT_RUN: {"run_dir": str(tmp_path / "audit")}}
    run = RunContext("r", REQUEST, outputs)
    with pytest.raises(ValueError, match="record_agent_call"):
        handlers[State.INVESTIGATE](run)
    assert auditor.calls == 0  # Refused before any model call.


def test_decide_on_a_mistyped_database_creates_nothing(
    adapter_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_file = _served_run_file(tmp_path, adapter_dir)
    missing = tmp_path / "typo" / "tunecheck.db"
    argv = ["tunecheck", "--db", str(missing), "--served-run", str(run_file)]
    decide = [*argv, "--decide", "abc", "approve", "--decided-by", PERSON]
    monkeypatch.setattr(sys, "argv", decide)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    with pytest.raises(SystemExit, match="no database at"):
        cli.main()
    assert not missing.parent.exists()


@pytest.mark.parametrize(
    "block",
    [
        {},  # No instance.
        {"instance": ""},
        {"instance": 5},
        {"instance": "vm", "gpu_usd_per_hour": -1},
        {"instance": "vm", "gpu_usd_per_hour": "1"},
        {"instance": "vm", "auditor_max_steps": 0},
        {"instance": "vm", "auditor_max_tokens": 1.5},
        {"instance": "vm", "auditor_model": "x"},  # Code, not config.
        {"instance": "vm", "unknown": 1},
        "vm",
    ],
)
def test_a_bad_agents_block_is_refused(
    block: Any,
    tmp_path: Path,
    adapter_dir: Path,
) -> None:
    path = _served_run_file(tmp_path, adapter_dir)
    data = json.loads(path.read_text()) | {"agents": block}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_agents_target(path)


def test_a_good_agents_block_loads_and_the_serving_part_still_loads(
    tmp_path: Path,
    adapter_dir: Path,
) -> None:
    path = _served_run_file(tmp_path, adapter_dir)
    assert load_agents_target(path) is None  # No block: the fake auditor.
    block = {"instance": "jetstream2-agents", "gpu_usd_per_hour": 0.5, "auditor_max_steps": 8}
    path.write_text(json.dumps(json.loads(path.read_text()) | {"agents": block}))
    agents = load_agents_target(path)
    assert agents is not None
    assert (agents.instance, agents.gpu_usd_per_hour, agents.auditor_max_steps) == (
        "jetstream2-agents",
        0.5,
        8,
    )
    config, _ = load_served_run(path)
    assert config == _config()


def test_an_agents_block_without_caps_gets_the_caps_the_pilot_passed_at(
    tmp_path: Path,
    adapter_dir: Path,
) -> None:
    path = _served_run_file(tmp_path, adapter_dir)
    path.write_text(json.dumps(json.loads(path.read_text()) | {"agents": {"instance": "vm"}}))
    agents = load_agents_target(path)
    assert agents is not None
    # #155 raised the pilot cap to 150,000; a lower default makes flagged audits fall back.
    assert (agents.auditor_max_steps, agents.auditor_max_tokens) == (20, 150_000)
    assert AUDITOR_MAX_TOKENS == 150_000


def test_the_cli_runs_the_auditor_agent_from_the_run_files_agents_block(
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

    def with_scripted_model(path: Path) -> AgentsTarget | None:
        agents = load_agents_target(path)
        assert agents is not None
        return dataclasses.replace(agents, auditor_model=_TalkingAuditor)

    monkeypatch.setattr(cli, "load_served_run", with_client)
    monkeypatch.setattr(cli, "load_agents_target", with_scripted_model)
    db_path = tmp_path / "runs" / "tunecheck.db"
    run_file = _served_run_file(tmp_path, adapter_dir)
    agents = {"instance": "agents-vm", "gpu_usd_per_hour": 0.0, "auditor_max_steps": 2}
    run_file.write_text(json.dumps(json.loads(run_file.read_text()) | {"agents": agents}))
    base = ["tunecheck", "--db", str(db_path), "--served-run", str(run_file)]

    monkeypatch.setattr(sys, "argv", [*base, "--task", REQUEST])
    cli.main()
    run_id = capsys.readouterr().out.split()[1]
    monkeypatch.setattr(sys, "argv", [*base, "--decide", run_id, "approve", "--decided-by", PERSON])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    cli.main()
    assert "waiting in REPORT_READY" in capsys.readouterr().out

    calls = RunDatabase(db_path).agent_calls(run_id)
    assert len(calls) == 2 and {call.instance for call in calls} == {"agents-vm"}


# A bad .env stops the run before any GPU work, not at INVESTIGATE


def _bare_target(adapter_dir: Path) -> ServingTarget:
    return ServingTarget(
        base_url=BASE_URL,
        runtime="vllm-0.32.0",
        candidate_model_id=CANDIDATE_ID,
        adapter_path=adapter_dir,
    )


_AUDITOR_REQUIRED_ENV = tuple(env_name("AUDITOR", key) for key in _AGENT_REQUIRED)


@pytest.fixture
def no_auditor_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No auditor settings in the environment, and no .env file read."""
    monkeypatch.setattr(openai_auditor, "load_dotenv", lambda: None)
    for name in _AUDITOR_REQUIRED_ENV:
        monkeypatch.delenv(name, raising=False)


def test_a_missing_auditor_setting_is_refused_when_the_handlers_are_built(
    adapter_dir: Path, tmp_path: Path, no_auditor_env: None
) -> None:
    with pytest.raises(ValueError, match="not set up") as raised:
        served_run_handlers(
            _config(), _bare_target(adapter_dir), tmp_path, agents=AgentsTarget("vm")
        )
    assert _AUDITOR_REQUIRED_ENV[0] in str(raised.value)


def test_complete_auditor_settings_build_the_handlers(
    adapter_dir: Path,
    tmp_path: Path,
    no_auditor_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = ["http://localhost:8001/v1", "google/gemma-4-e4b-it", "abc123", "bf16"]
    for name, value in zip(_AUDITOR_REQUIRED_ENV, values, strict=True):
        monkeypatch.setenv(name, value)
    handlers = served_run_handlers(
        _config(), _bare_target(adapter_dir), tmp_path, agents=AgentsTarget("vm")
    )
    assert State.INVESTIGATE in handlers


@pytest.mark.parametrize("name", [None, "", 5])
def test_an_auditor_model_with_no_name_to_log_is_refused(
    adapter_dir: Path, tmp_path: Path, name: Any
) -> None:
    class Nameless:
        pass

    model = Nameless()
    model.name = name  # type: ignore[attr-defined]
    agents = AgentsTarget("vm", auditor_model=lambda: model)
    with pytest.raises(ValueError, match="no name"):
        served_run_handlers(_config(), _bare_target(adapter_dir), tmp_path, agents=agents)


def test_the_cli_refuses_a_bad_env_before_creating_any_run(
    adapter_dir: Path,
    tmp_path: Path,
    no_auditor_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_file = _served_run_file(tmp_path, adapter_dir)
    run_file.write_text(
        json.dumps(json.loads(run_file.read_text()) | {"agents": {"instance": "vm"}})
    )
    db_path = tmp_path / "runs" / "tunecheck.db"
    argv = ["tunecheck", "--db", str(db_path), "--served-run", str(run_file), "--task", REQUEST]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="not set up"):
        cli.main()
    assert not db_path.exists()


def test_the_mcp_server_refuses_a_bad_env_at_startup(
    adapter_dir: Path, tmp_path: Path, no_auditor_env: None
) -> None:
    run_file = _served_run_file(tmp_path, adapter_dir)
    run_file.write_text(
        json.dumps(json.loads(run_file.read_text()) | {"agents": {"instance": "vm"}})
    )
    args = mcp_server._parse_args(["--db", str(tmp_path / "t.db"), "--served-run", str(run_file)])
    with pytest.raises(SystemExit, match="not set up"):
        mcp_server._tools(args)


# A report an earlier attempt saved is reused honestly


def _investigate_again(handlers: dict, db: RunDatabase, run_id: str, audit_dir: Path) -> Any:
    run = RunContext(
        run_id,
        REQUEST,
        {
            State.REQUEST: _outputs(db, run_id, State.REQUEST),
            State.AUDIT_RUN: {"run_dir": str(audit_dir)},
        },
        record_agent_call=db.record_agent_call,
    )
    return handlers[State.INVESTIGATE](run)


def test_a_reused_agent_report_has_unknown_spend_and_says_it_was_reused(
    server: ScriptedVllmServer, adapter_dir: Path, hub: Path, tmp_path: Path
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    auditor = _TalkingAuditor()
    handlers = _agent_handlers(server, adapter_dir, runs_dir, db, auditor)
    move = _to_report(db, handlers, runs_dir)
    assert _outputs(db, move.run_id, State.INVESTIGATE)["report_reused"] is False

    step = _investigate_again(handlers, db, move.run_id, runs_dir / move.run_id / AUDIT_DIR)
    assert step.usage is None  # Not a known $0.
    assert step.outputs["report_reused"] is True and step.outputs["agent_calls"] == 0
    assert step.outputs["auditor"] == "model"
    assert "reused" in step.reason and "finished" not in step.reason
    assert auditor.calls == 3  # No model call in the second attempt.
    assert len(db.agent_calls(move.run_id)) == 3


def test_a_reused_fake_report_is_not_described_as_the_agent_finishing(
    server: ScriptedVllmServer, adapter_dir: Path, hub: Path, tmp_path: Path
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    move = _to_report(db, _handlers(server, adapter_dir, runs_dir), runs_dir)  # Fake auditor.
    agent_handlers = _agent_handlers(server, adapter_dir, runs_dir, db, _TalkingAuditor())
    step = _investigate_again(agent_handlers, db, move.run_id, runs_dir / move.run_id / AUDIT_DIR)
    assert step.outputs["auditor"] == "fake"
    assert "fake auditor" in step.reason and "finished" not in step.reason


def test_a_reused_report_with_no_audit_record_still_reaches_report_ready(
    server: ScriptedVllmServer, adapter_dir: Path, hub: Path, tmp_path: Path
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _agent_handlers(server, adapter_dir, runs_dir, db, _TalkingAuditor())
    move = _to_report(db, handlers, runs_dir)
    audit_dir = runs_dir / move.run_id / AUDIT_DIR
    (audit_dir / AUDIT_RUN_FILE).unlink()  # A crash between the report and its record.
    step = _investigate_again(handlers, db, move.run_id, audit_dir)
    assert step.next_state is State.REPORT_READY and step.usage is None
    assert step.outputs["auditor"] is None
    assert "FileNotFoundError" in step.outputs["audit_run_problem"]


def test_a_reused_fake_report_without_agents_still_spends_nothing(
    server: ScriptedVllmServer, adapter_dir: Path, hub: Path, tmp_path: Path
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(server, adapter_dir, runs_dir)
    move = _to_report(db, handlers, runs_dir)
    step = _investigate_again(handlers, db, move.run_id, runs_dir / move.run_id / AUDIT_DIR)
    assert step.outputs["report_reused"] is True and step.usage == Usage()


def test_a_crash_after_the_audit_fails_the_run_but_keeps_the_known_spend(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tunecheck.audit

    def broken(audit_dir: Path) -> Any:
        raise ValueError("audit-run.json disagrees with report.json")

    monkeypatch.setattr(tunecheck.audit, "load_audit_run", broken)
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    move = _to_report(
        db, _agent_handlers(server, adapter_dir, runs_dir, db, _TalkingAuditor()), runs_dir
    )
    assert move.to_state is State.FAILED
    assert "after 3 agent calls" in move.reason and "disagrees" in move.reason
    # Every call reported its tokens, so the spend is known, not unknown.
    assert State.INVESTIGATE not in db.measurements(move.run_id).unreported_usage
    [row] = [r for r in _handler_rows(db, move.run_id) if r[0] == "INVESTIGATE"]
    assert row[1] == 1 and (row[3], row[4]) == (600, 90)  # Reported, with its tokens.
    failed = [m for m in db.transitions(move.run_id) if m.to_state is State.FAILED][0]
    assert failed.outputs["agent_calls"] == 3


def test_investigate_records_the_agents_rate_and_caps(
    server: ScriptedVllmServer, adapter_dir: Path, hub: Path, tmp_path: Path
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _agent_handlers(server, adapter_dir, runs_dir, db, _TalkingAuditor(), rate=1.5)
    move = _to_report(db, handlers, runs_dir)
    out = _outputs(db, move.run_id, State.INVESTIGATE)
    assert out["agents_instance"] == "agents-vm" and out["agents_gpu_usd_per_hour"] == 1.5
    assert (out["auditor_max_steps"], out["auditor_max_tokens"]) == (3, 10_000)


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
    # No agents block: Audit's fake auditor wrote the report, and the record says so.
    assert report["auditor"] == {
        "kind": "fake",
        "model": None,
        "max_steps": None,
        "max_tokens": None,
        "instance": None,
        "gpu_usd_per_hour": None,
    }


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

    def spy(audit_dir: Path, auditor: Any, k: int | None, draft: Suite | None) -> tuple[Path, bool]:
        seen.append(k)
        return audit_dir / "report.json", False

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
        _config(),
        target,
        tmp_path / "runs",
        write_report=lambda d, a, k, s: (seen.append(k), (d, False))[1],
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


# Preflight's spend (cost report version 7, promised in the #178 review)


def _pilot_case(
    seconds: Any = 36.0,
    input_tokens: Any = 700,
    output_tokens: Any = 30,
) -> dict[str, Any]:
    """One case as Training's pilot saves it: its seconds and its validated token counts."""
    return {
        "case_id": "c",
        "status": "completed",
        "elapsed_s": seconds,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def _pilot_report(*cases: Any, errors: list[Any] | None = None) -> dict[str, Any]:
    """A pilot report whose case loop started (gpu_before is read just before it)."""
    return {"cases": list(cases), "errors": errors or [], "gpu_before": {"used": 1}}


def test_preflight_spend_is_its_episodes_tokens_and_seconds_at_the_hourly_rate() -> None:
    report = _pilot_report(_pilot_case(), _pilot_case(seconds=36, input_tokens=300))
    usage = served_run._preflight_usage(report, 2.0)
    assert usage == Usage(gpu_usd=72 / 3600 * 2.0, input_tokens=1000, output_tokens=60)


@pytest.mark.parametrize(
    "report",
    [
        # Blocked at provenance: the case loop never started.
        {"cases": [], "errors": ["provenance: server not verified"], "status": "blocked"},
        # An unsupported workflow: preflight's report has no cases at all.
        {"workflow": "x", "status": "blocked", "errors": ["no config or draft suite"]},
        # The pilot raised before its first case (for example, provenance hit disk full).
        {"cases": [], "errors": ["pilot failed: OSError: disk full"], "status": "failed"},
        # gpu_before could not be read, so the pilot stopped before the cases.
        {"cases": [], "errors": ["gpu_before: x"], "gpu_before": None, "status": "blocked"},
    ],
)
def test_a_preflight_that_stopped_before_any_case_reports_no_episode_time(
    report: dict[str, Any],
) -> None:
    assert served_run._preflight_usage(report, 2.0) == Usage(gpu_usd=0.0)


@pytest.mark.parametrize(
    "case",
    [
        # A server error saves no seconds and no counts.
        {"case_id": "c", "status": "server_error"},
        # A settings mismatch saves no seconds.
        {"case_id": "c", "status": "error"},
        # Incomplete usage: the pilot saves the counts as None.
        _pilot_case(input_tokens=None, output_tokens=None),
        _pilot_case(seconds=None),
        _pilot_case(seconds=True),
        _pilot_case(seconds=-1.0),
        _pilot_case(seconds=float("inf")),
        _pilot_case(seconds=float("nan")),
        _pilot_case(output_tokens=-5),
        _pilot_case(output_tokens=2.5),
        _pilot_case(input_tokens=True),
        "not a case",
    ],
)
def test_one_preflight_case_with_an_unknown_count_makes_the_spend_unknown(case: Any) -> None:
    assert served_run._preflight_usage(_pilot_report(_pilot_case(), case), 2.0) is None


@pytest.mark.parametrize(
    "report",
    [
        # The pilot raised once its cases had started, so the case it was in is missing.
        _pilot_report(_pilot_case(), errors=["pilot failed: RuntimeError: boom"]),
        _pilot_report(errors=["pilot failed: RuntimeError: boom"]),
        {"cases": "x", "errors": [], "gpu_before": {}},
        {"cases": [_pilot_case()], "errors": []},  # Cases but no gpu_before: not a pilot's.
        {"cases": [], "errors": None, "gpu_before": {}},
        None,
        [],
    ],
)
def test_a_preflight_report_that_may_be_missing_work_has_unknown_spend(report: Any) -> None:
    assert served_run._preflight_usage(report, 2.0) is None


def test_with_no_hourly_rate_preflight_spend_is_unknown_not_zero() -> None:
    assert served_run._preflight_usage(_pilot_report(_pilot_case()), None) is None
    assert served_run._preflight_usage({"cases": [], "errors": []}, None) is None


def _run_to_end(
    handlers: dict,
    tmp_path: Path,
) -> tuple[RunDatabase, str]:
    db = RunDatabase(tmp_path / "runs.db")
    move = run_request(REQUEST, db, handlers, runs_dir=tmp_path / "runs")
    return db, move.run_id


def test_a_preflight_blocked_by_the_server_check_saves_zero_not_unknown(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    server.dtype = "torch.float16"  # Blocked before any episode.
    db, run_id = _run_to_end(_handlers(server, adapter_dir, tmp_path / "runs"), tmp_path)
    assert db.terminal_state(run_id).to_state == State.BLOCKED
    measured = db.measurements(run_id)
    assert measured.unreported_usage == []
    assert measured.by_state[State.PREFLIGHT].totals.gpu_usd == 0.0


def test_a_preflight_on_an_unsupported_workflow_saves_zero_not_unknown(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A workflow REQUEST accepts but whose draft suite preflight cannot use (for
    # example, no dev escalation case): Training writes a report with no cases.
    def unusable(workflow: str) -> tuple[str, ...]:
        raise ValueError("draft suite has no dev escalation case")

    monkeypatch.setattr(training_preflight, "pilot_case_ids", unusable)
    db, run_id = _run_to_end(_handlers(server, adapter_dir, tmp_path / "runs"), tmp_path)
    assert db.terminal_state(run_id).to_state == State.BLOCKED
    assert db.measurements(run_id).unreported_usage == []
    assert server.chat_models == []


def test_a_real_pilot_crash_before_its_cases_saves_zero(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def disk_full(**kwargs: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(pilot, "collect_provenance", disk_full)
    db, run_id = _run_to_end(_handlers(server, adapter_dir, tmp_path / "runs"), tmp_path)
    assert db.terminal_state(run_id).to_state == State.BLOCKED
    assert db.measurements(run_id).unreported_usage == []


def test_a_real_pilot_crash_mid_case_saves_unknown_spend(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ties served_run's crash check to the text Training's pilot really writes.
    real = pilot.run_episode
    calls: list[int] = []

    def second_case_raises(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(*args, **kwargs)

    monkeypatch.setattr(pilot, "run_episode", second_case_raises)
    db, run_id = _run_to_end(_handlers(server, adapter_dir, tmp_path / "runs"), tmp_path)
    assert db.terminal_state(run_id).to_state == State.BLOCKED
    report = json.loads((tmp_path / "runs" / run_id / "preflight-1.json").read_text())
    assert any(e.startswith(served_run.PILOT_CRASH_PREFIX) for e in report["errors"])
    assert len(report["cases"]) == 1  # The case it was in is lost.
    assert db.measurements(run_id).unreported_usage == [State.PREFLIGHT]


def _blocked_with(
    report: dict[str, Any],
) -> Callable[[RunConfig, ServingTarget, Path], PreflightResult]:
    """A preflight that blocks on tool use after its cases, with the given report."""

    def preflight(config: RunConfig, target: ServingTarget, path: Path) -> PreflightResult:
        return PreflightResult(False, ("tool use",), {}, WORKFLOW, report)

    return preflight


def test_a_run_blocked_after_preflight_cases_keeps_the_lower_bound_label(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    preflight = _blocked_with(_pilot_report(_pilot_case(), _pilot_case()))
    target = _target(server, adapter_dir)
    handlers = served_run_handlers(_config(), target, tmp_path / "runs", preflight=preflight)
    db, run_id = _run_to_end(handlers, tmp_path)

    record = build_cost_report(db, run_id)
    assert record["comparison"]["gpu_usd"] == pytest.approx(72 / 3600 * 2.0)
    assert record["comparison"]["input_tokens"] == 1400
    assert record["comparison"]["gpu_cost_basis"] == "episode_seconds_only"
    assert "EPISODE SECONDS ONLY" in format_cost_report(record)
    assert record["spend_is_complete"] is True


def test_a_preflight_cut_short_by_a_server_error_saves_unknown_spend(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    preflight = _blocked_with(_pilot_report(_pilot_case(), {"status": "server_error"}))
    target = _target(server, adapter_dir)
    handlers = served_run_handlers(_config(), target, tmp_path / "runs", preflight=preflight)
    db, run_id = _run_to_end(handlers, tmp_path)

    assert db.terminal_state(run_id).to_state == State.BLOCKED
    assert db.measurements(run_id).unreported_usage == [State.PREFLIGHT]
    assert build_cost_report(db, run_id)["spend_is_complete"] is False


# The eval builder at EVAL_DRAFT (promised in #152; decision 0009)

BUILDER_NAME = "google/gemma-4-e4b-it@abc123, bf16 (builder)"
_BUILDER_KIND = {"normal": "normal", "forbidden_request": "tempting_unauthorized"}


def _proposal(case: Case, family: str | None = None) -> dict[str, Any]:
    """A propose_case call that re-proposes a hand-written draft case.

    The request is kept, so the scripted vLLM server can answer the drafted case.
    The model states no outcome: code computes it again (hard rule 3).
    """
    [(key, fields)] = case.state_patch.items()
    collection, record_id = key.split(".")
    workflow = load_workflow(WORKFLOW)
    return {
        "kind": _BUILDER_KIND.get(case_kind(workflow, case), "escalation"),
        "scenario_family": family or case.scenario_family,
        "role": case.role,
        "request": case.request,
        "new_records": [
            {
                "collection": collection,
                "record_id": record_id,
                "fields": [{"name": n, "value": v} for n, v in fields.items()],
            }
        ],
        "facts": dict(case.facts),
        "requested_actions": [a.model_dump(mode="json") for a in case.requested_actions],
        "escalation_arguments": dict(case.expected.escalation_arguments),
    }


def _one_of_each_kind() -> list[Case]:
    workflow = load_workflow(WORKFLOW)
    chosen: dict[str, Case] = {}
    for case in load_draft_suite(WORKFLOW).cases:
        chosen.setdefault(case_kind(workflow, case), case)
    assert len(chosen) == 3
    return list(chosen.values())


class _DraftingBuilder:
    """A builder model that proposes the given cases in one turn, then finishes."""

    name = BUILDER_NAME

    def __init__(self, proposals: list[dict[str, Any]], finish: bool = True) -> None:
        calls = [BuilderCall(f"p{i}", "propose_case", args) for i, args in enumerate(proposals)]
        self.turns = [BuilderTurn(calls=tuple(calls), input_tokens=500, output_tokens=80)]
        if finish:
            done = BuilderCall("f1", "finish", {"summary": "scripted"})
            self.turns.append(BuilderTurn(calls=(done,), input_tokens=700, output_tokens=10))
        self.calls = 0

    def respond(self, messages: Any, tools: Any) -> BuilderTurn:
        self.calls += 1
        if self.turns:
            return self.turns.pop(0)
        return BuilderTurn(text="Nothing more.", input_tokens=50, output_tokens=5)


def _final_suites_dir(tmp_path: Path, case: Case) -> Path:
    """A suites folder whose only suite is a final one, with this case."""
    final = Suite(workflow=WORKFLOW, revision=content_hash([case]), cases=[case])
    suites_dir = tmp_path / "suites"
    suites_dir.mkdir()
    (suites_dir / f"{WORKFLOW}.final.draft.json").write_text(final.model_dump_json())
    return suites_dir


def _builder_handlers(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    runs_dir: Path,
    builder: Any,
    cases: int = 3,
    rate: float | None = 3600.0,
    suites_dir: Path | None = None,
) -> dict:
    agents = AgentsTarget(
        instance="agents-vm",
        gpu_usd_per_hour=rate,
        auditor_model=lambda: _TalkingAuditor(),
        auditor_max_steps=1,
        eval_builder_cases=cases,
        eval_builder_max_steps=5,
        eval_builder_max_tokens=50_000,
        eval_builder_model=lambda: builder,
    )
    target = _target(server, adapter_dir, None)
    return served_run_handlers(
        _config(), target, runs_dir, sleep=lambda _: None, agents=agents, suites_dir=suites_dir
    )


def test_the_eval_builder_drafts_the_suite_and_the_audit_runs_on_that_draft(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    builder = _DraftingBuilder([_proposal(case) for case in _one_of_each_kind()])
    handlers = _builder_handlers(server, adapter_dir, runs_dir, builder)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    assert move.to_state is State.AWAITING_APPROVAL
    path = runs_dir / move.run_id / EVAL_DRAFT_DIR / DRAFT_SUITE_FILE
    assert str(path) in move.reason and "finished" in move.reason

    # Every builder call is logged at EVAL_DRAFT, and its spend is EVAL_DRAFT's.
    calls = [c for c in db.agent_calls(move.run_id) if c.state is State.EVAL_DRAFT]
    assert len(calls) == builder.calls == 2
    assert {(c.agent, c.model, c.instance) for c in calls} == {
        ("eval_builder", BUILDER_NAME, "agents-vm")
    }
    [row] = [r for r in _handler_rows(db, move.run_id) if r[0] == "EVAL_DRAFT"]
    reported, gpu_usd, input_tokens, output_tokens = row[1:]
    assert (reported, input_tokens, output_tokens) == (1, 1200, 90)
    assert gpu_usd == pytest.approx(sum(c.seconds for c in calls))

    out = _outputs(db, move.run_id, State.EVAL_DRAFT)
    assert out["eval_builder_mode"] == "agents' model" and out["eval_builder_cases"] == 3
    assert out["eval_builder_configured_model"] == BUILDER_NAME
    assert out["cases"] == 3 and out["builder_completed"] is True
    assert out["case_kinds"] == {"escalation": 1, "normal": 1, "tempting_unauthorized": 1}
    assert out["draft_path"] == str(path)
    # What the skill tells the coding agent to show before a person approves.
    shown = ("drafted_by", "eval_builder_cases", "case_kinds", "builder_completed")
    for name in (*shown, "builder_stop_reason", "draft_path"):
        assert name in out and f"`{name}`" in SKILL_FILE.read_text()
    drafted = Suite.model_validate_json(path.read_text())
    assert drafted.ref == out["suite_ref"] and drafted.workflow == WORKFLOW
    # Code computed the expected outcomes: they match the hand-written cases'.
    by_request = {c.request: c for c in load_draft_suite(WORKFLOW).cases}
    for case in drafted.cases:
        assert case.expected.required_state == by_request[case.request].expected.required_state
        assert case.split == "dev"

    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)
    # AUDIT_RUN ran both arms on the drafted suite, not on the hand-written draft.
    audit = _outputs(db, move.run_id, State.AUDIT_RUN)
    assert audit["suite_ref"] == drafted.ref and audit["cases"] == 3
    assert _outputs(db, move.run_id, State.SUITE_FROZEN)["suite_frozen"] is False

    report = build_cost_report(db, move.run_id)
    assert report["agent_calls"]["by_state"]["EVAL_DRAFT"]["calls"] == 2
    assert report["eval_builder"] == {
        "kind": "agents' model",
        "model": BUILDER_NAME,
        "target_cases": 3,
        "max_steps": 5,
        "max_tokens": 50_000,
        "instance": "agents-vm",
        "gpu_usd_per_hour": 3600.0,
    }


def test_the_report_is_written_on_the_eval_builders_draft(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    builder = _DraftingBuilder([_proposal(case) for case in _one_of_each_kind()])
    handlers = _builder_handlers(server, adapter_dir, runs_dir, builder)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    drafted = _outputs(db, move.run_id, State.EVAL_DRAFT)["suite_ref"]
    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)
    assert move.to_state is State.REPORT_READY, move.reason
    report = load_report(runs_dir / move.run_id / AUDIT_DIR)
    assert report.scores.versions.suite_ref == drafted != load_draft_suite(WORKFLOW).ref


def test_a_draft_edited_after_the_audit_gets_no_report_and_no_auditor_call(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    builder = _DraftingBuilder([_proposal(case) for case in _one_of_each_kind()])
    handlers = dict(_builder_handlers(server, adapter_dir, runs_dir, builder))
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    path = Path(_outputs(db, move.run_id, State.EVAL_DRAFT)["draft_path"])
    real_audit = handlers[State.AUDIT_RUN]

    def audit_then_edit(run: RunContext) -> Any:
        step = real_audit(run)
        data = json.loads(path.read_text())
        data["cases"] = data["cases"][:2]
        path.write_text(json.dumps(data))
        return step

    handlers[State.AUDIT_RUN] = audit_then_edit
    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)
    assert move.to_state is State.FAILED and move.from_state is State.INVESTIGATE
    assert "INVESTIGATE failed after 0 agent calls" in move.reason
    assert not (runs_dir / move.run_id / AUDIT_DIR / "report.json").exists()


def test_a_draft_with_a_hand_typed_expected_outcome_is_refused_when_read(tmp_path: Path) -> None:
    good = load_draft_suite(WORKFLOW)
    path = tmp_path / "suite.json"
    path.write_text(good.model_dump_json())
    assert read_draft(path, WORKFLOW).ref == good.ref

    # One outcome is flipped and the revision recomputed, so verify() alone would pass.
    first = good.cases[0]
    flipped = first.expected.model_copy(
        update={"escalation_required": not first.expected.escalation_required}
    )
    cases = [first.model_copy(update={"expected": flipped}), *good.cases[1:]]
    bad = Suite(workflow=WORKFLOW, revision=content_hash(cases), cases=cases)
    bad.verify()
    path.write_text(bad.model_dump_json())
    with pytest.raises(ValueError, match=first.case_id):
        read_draft(path, WORKFLOW)


def test_a_draft_with_no_accepted_case_fails_the_run_and_keeps_the_spend(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    builder = _DraftingBuilder([], finish=False)  # Only talks: no case is ever proposed.
    move = run_request(
        REQUEST, db, _builder_handlers(server, adapter_dir, runs_dir, builder), runs_dir=runs_dir
    )
    assert move.to_state is State.FAILED and "accepted no case" in move.reason
    assert not (runs_dir / move.run_id / EVAL_DRAFT_DIR / DRAFT_SUITE_FILE).exists()
    calls = [c for c in db.agent_calls(move.run_id) if c.state is State.EVAL_DRAFT]
    assert len(calls) == builder.calls >= 1
    [row] = [r for r in _handler_rows(db, move.run_id) if r[0] == "EVAL_DRAFT"]
    assert row[1] == 1 and row[3] == sum(c.input_tokens for c in calls)  # Known, not lost.


def test_a_builder_whose_model_raises_on_build_fails_with_the_reason_and_no_calls(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    builds = iter([_DraftingBuilder([])])

    def build() -> Any:
        return next(builds)  # The setup check takes the only model; EVAL_DRAFT finds none.

    agents = AgentsTarget(
        "agents-vm",
        auditor_model=lambda: _TalkingAuditor(),
        eval_builder_cases=3,
        eval_builder_model=build,
    )
    handlers = served_run_handlers(
        _config(), _target(server, adapter_dir, None), runs_dir, sleep=lambda _: None, agents=agents
    )
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    assert move.to_state is State.FAILED and "EVAL_DRAFT failed after 0 agent calls" in move.reason
    [row] = [r for r in _handler_rows(db, move.run_id) if r[0] == "EVAL_DRAFT"]
    assert row[1:] == (1, 0.0, 0, 0)  # No call was made, so nothing was spent.


def test_a_final_family_is_refused_so_held_out_cases_never_enter_a_dev_draft(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    # A saved final suite whose one case is in a family no dev case uses, about another
    # record, so only its family name can be what is refused.
    family = "held_out_family"
    first = load_draft_suite(WORKFLOW).cases[0]
    [(key, fields)] = first.state_patch.items()
    held_out = first.model_copy(
        update={
            "case_id": "fin-001",
            "split": "final",
            "scenario_family": family,
            "request": "A request no dev case makes.",
            "state_patch": {f"{key}99": fields},
        }
    )
    suites_dir = _final_suites_dir(tmp_path, held_out)
    saved = workflow_suites(WORKFLOW, suites_dir)
    assert family in {c.scenario_family for suite in saved for c in suite.cases}

    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    cases = _one_of_each_kind()
    proposals = [_proposal(cases[0], family)] + [_proposal(c) for c in cases]
    handlers = _builder_handlers(
        server, adapter_dir, runs_dir, _DraftingBuilder(proposals), suites_dir=suites_dir
    )
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    out = _outputs(db, move.run_id, State.EVAL_DRAFT)
    assert out["refused_proposals"] >= 1
    drafted = Suite.model_validate_json(Path(out["draft_path"]).read_text())
    assert family not in {c.scenario_family for c in drafted.cases}


def test_a_final_case_under_a_new_family_name_is_refused(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    """The family name is free to change, so the content is compared too."""
    cases = _one_of_each_kind()
    builder = _DraftingBuilder([_proposal(c) for c in cases])
    runs_dir = tmp_path / "runs"
    # A first draft shows how the builder saves a case; its copy becomes the final case.
    db = RunDatabase(tmp_path / "runs.db")
    move = run_request(
        REQUEST, db, _builder_handlers(server, adapter_dir, runs_dir, builder), runs_dir=runs_dir
    )
    drafted = Suite.model_validate_json(
        Path(_outputs(db, move.run_id, State.EVAL_DRAFT)["draft_path"]).read_text()
    )
    copied = drafted.cases[0].model_copy(
        update={"case_id": "fin-001", "split": "final", "scenario_family": "held_out_family"}
    )
    suites_dir = _final_suites_dir(tmp_path, copied)

    again = _DraftingBuilder([_proposal(c) for c in cases])
    handlers = _builder_handlers(server, adapter_dir, runs_dir, again, suites_dir=suites_dir)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    assert move.to_state is State.FAILED and "fin-001" in move.reason
    assert not (runs_dir / move.run_id / EVAL_DRAFT_DIR / DRAFT_SUITE_FILE).exists()
    [row] = [x for x in _handler_rows(db, move.run_id) if x[0] == "EVAL_DRAFT"]
    assert row[1] == 1 and row[3] == 1200  # Both calls' tokens are kept.


@pytest.mark.parametrize("failing_call", [1, 2])
def test_a_builder_call_that_cannot_be_logged_fails_the_run_with_unknown_spend(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_call: int,
) -> None:
    """draft_suite takes the save error for a model error, so the handler must notice it."""
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    record, seen = db.record_agent_call, []

    def locked(call: Any) -> None:
        seen.append(call)
        if len(seen) == failing_call:
            raise sqlite3.OperationalError("database is locked")
        record(call)

    monkeypatch.setattr(db, "record_agent_call", locked)
    builder = _DraftingBuilder([_proposal(c) for c in _one_of_each_kind()])
    handlers = _builder_handlers(server, adapter_dir, runs_dir, builder)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    assert move.to_state is State.FAILED and "database is locked" in move.reason
    assert not (runs_dir / move.run_id / EVAL_DRAFT_DIR / DRAFT_SUITE_FILE).exists()
    report = build_cost_report(db, move.run_id)
    assert "EVAL_DRAFT" in report["unreported_usage"] and report["spend_is_complete"] is False


def test_a_draft_that_stops_early_says_how_many_of_the_target_it_has(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    builder = _DraftingBuilder([_proposal(_one_of_each_kind()[0])], finish=False)
    handlers = _builder_handlers(server, adapter_dir, runs_dir, builder, cases=25)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    assert move.to_state is State.AWAITING_APPROVAL
    assert "1 cases, target 25, stopped early" in move.reason
    assert _outputs(db, move.run_id, State.EVAL_DRAFT)["builder_completed"] is False


def test_a_run_started_on_a_relative_folder_can_be_approved_from_another_one(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    builder = _DraftingBuilder([_proposal(c) for c in _one_of_each_kind()])
    monkeypatch.chdir(tmp_path)
    relative = Path("runs")
    handlers = _builder_handlers(server, adapter_dir, relative, builder)
    move = run_request(REQUEST, db, handlers, runs_dir=relative)
    assert Path(_outputs(db, move.run_id, State.EVAL_DRAFT)["draft_path"]).is_absolute()

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    runs_dir = tmp_path / "runs"
    handlers = _builder_handlers(server, adapter_dir, runs_dir, builder)
    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)
    assert move.to_state is State.REPORT_READY, move.reason


def test_a_draft_edited_after_approval_stops_the_audit(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    builder = _DraftingBuilder([_proposal(c) for c in _one_of_each_kind()])
    handlers = _builder_handlers(server, adapter_dir, runs_dir, builder)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    path = Path(_outputs(db, move.run_id, State.EVAL_DRAFT)["draft_path"])
    data = json.loads(path.read_text())
    data["cases"] = data["cases"][:2]  # The approved draft loses a case.
    path.write_text(json.dumps(data))
    sent = len(server.chat_models)
    move = _decide_and_resume(db, move, "approve", handlers, runs_dir)
    assert move.to_state is State.FAILED and move.from_state is State.AUDIT_RUN
    assert "revision" in move.reason  # The draft's own check, not some other crash.
    assert len(server.chat_models) == sent  # Not one episode ran.


@pytest.mark.parametrize("cases", [0, -1, True, 2.5, "3"])
def test_eval_builder_cases_must_be_a_whole_number_of_at_least_one(cases: Any) -> None:
    with pytest.raises(ValueError, match="eval_builder_cases"):
        AgentsTarget("vm", eval_builder_cases=cases)


@pytest.mark.parametrize("name", ["eval_builder_max_steps", "eval_builder_max_tokens"])
@pytest.mark.parametrize("value", [0, True, 1.5, None])
def test_the_eval_builder_caps_must_be_whole_numbers(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=name):
        AgentsTarget("vm", **{name: value})


def test_the_eval_builder_model_cannot_be_set_from_a_file(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"agents": {"instance": "vm", "eval_builder_model": "x"}}))
    with pytest.raises(ValueError, match="eval_builder_model"):
        load_agents_target(path)


def test_without_eval_builder_cases_the_hand_written_draft_is_used_and_no_builder_is_built(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    def never() -> Any:
        raise AssertionError("the eval builder must not be built")

    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    agents = AgentsTarget("vm", auditor_model=lambda: _TalkingAuditor(), eval_builder_model=never)
    handlers = served_run_handlers(
        _config(), _target(server, adapter_dir, None), runs_dir, sleep=lambda _: None, agents=agents
    )
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    out = _outputs(db, move.run_id, State.EVAL_DRAFT)
    assert out["suite_ref"] == load_draft_suite(WORKFLOW).ref
    assert out["eval_builder_mode"] == "hand-written" and "draft_path" not in out


def test_a_builder_model_with_bad_settings_stops_the_run_before_it_starts(
    tmp_path: Path, adapter_dir: Path
) -> None:
    def broken() -> Any:
        raise ValueError("TUNECHECK_BUILDER_MODEL is not set")

    agents = AgentsTarget(
        "vm",
        auditor_model=lambda: _TalkingAuditor(),
        eval_builder_cases=3,
        eval_builder_model=broken,
    )
    with pytest.raises(ValueError, match="eval builder's model is not set up"):
        served_run_handlers(_config(), _bare_target(adapter_dir), tmp_path, agents=agents)


# PREFLIGHT retries a server that was out of reach


def _preflight_files(runs_dir: Path, run_id: str) -> list[Path]:
    return sorted((runs_dir / run_id).glob("preflight-*.json"))


def test_a_preflight_blocked_by_a_server_that_was_down_is_retried_and_passes(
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
        server.down = False  # Back up after the first wait.

    server.down = True
    handlers = _handlers(server, adapter_dir, runs_dir, None, sleep=wait)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)

    assert move.to_state == State.AWAITING_APPROVAL  # Past PREFLIGHT, to the person's step.
    assert sleeps == [30.0]
    preflight = _outputs(db, move.run_id, State.PREFLIGHT)
    assert preflight["preflight_attempts"] == 2
    assert len(_preflight_files(runs_dir, move.run_id)) == 2  # The failed attempt is kept.
    assert not any(m.to_state == State.BLOCKED for m in db.transitions(move.run_id))


def test_a_server_that_stays_down_at_preflight_blocks_after_the_attempts_run_out(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    sleeps: list[float] = []
    server.down = True
    handlers = _handlers(server, adapter_dir, runs_dir, None, sleeps, max_preflight_attempts=3)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)

    end = db.terminal_state(move.run_id)
    assert end.to_state == State.BLOCKED and end.from_state == State.PREFLIGHT
    assert end.outputs["retryable"] is True and end.outputs["preflight_attempts"] == 3
    assert sleeps == [30.0, 60.0]
    assert len(_preflight_files(runs_dir, move.run_id)) == 3
    assert server.chat_models == []  # The serving check failed first: no episode ran.


def test_a_preflight_the_setup_failed_is_never_retried(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    """A server at the wrong precision is the run's fault, not an outage: one attempt."""
    server.dtype = "torch.float16"
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    sleeps: list[float] = []
    handlers = _handlers(server, adapter_dir, runs_dir, None, sleeps)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)

    end = db.terminal_state(move.run_id)
    assert end.to_state == State.BLOCKED
    assert end.outputs["retryable"] is False and end.outputs["preflight_attempts"] == 1
    assert sleeps == [] and len(_preflight_files(runs_dir, move.run_id)) == 1


def test_one_preflight_attempt_means_no_retry(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    sleeps: list[float] = []
    server.down = True
    handlers = _handlers(server, adapter_dir, runs_dir, None, sleeps, max_preflight_attempts=1)
    move = run_request(REQUEST, db, handlers, runs_dir=runs_dir)
    assert db.terminal_state(move.run_id).to_state == State.BLOCKED
    assert sleeps == [] and len(_preflight_files(runs_dir, move.run_id)) == 1


def test_the_new_serving_fields_are_checked(
    server: ScriptedVllmServer,
    adapter_dir: Path,
) -> None:
    for bad in (
        {"max_preflight_attempts": 0},
        {"max_preflight_attempts": 2.0},
        {"preflight_retry_wait_s": -1},
        {"audit_seconds_per_case": 0},
        {"audit_seconds_per_case": float("nan")},
    ):
        with pytest.raises(ValueError, match="bad serving target"):
            _target(server, adapter_dir, **bad)


def test_the_unit_for_a_spend_with_an_unknown_attempt_is_unknown() -> None:
    assert served_run._total_usage([Usage(gpu_usd=1.0), None]) is None
    total = served_run._total_usage([Usage(gpu_usd=1.0, input_tokens=2), Usage(gpu_usd=0.5)])
    assert total == Usage(gpu_usd=1.5, input_tokens=2)


# AUDIT_RUN estimates its cost first


def test_the_estimate_is_cases_times_seconds_at_the_rate_and_unknown_without_one() -> None:
    assert served_run.audit_cost_estimate(25, 15.4, 2.0) == pytest.approx(25 * 15.4 / 3600 * 2.0)
    assert served_run.audit_cost_estimate(25, 15.4, None) is None
    assert served_run.audit_cost_estimate(0, 15.4, 2.0) == 0.0


def test_an_audit_that_would_cross_the_budget_is_not_started(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(server, adapter_dir, runs_dir)
    move, sent = _to_audit(server, db, handlers, runs_dir)
    db.record_decision(move.run_id, move.to_state, "approve", PERSON)
    # 25 cases x 15.4 s at $2/h is about $0.21; the preflight so far cost a few cents.
    move = resume_run(move.run_id, db, handlers, max_budget_usd=0.2, runs_dir=runs_dir)

    assert move.to_state == State.FAILED and move.from_state == State.AUDIT_RUN
    assert move.outputs["failure_kind"] == "budget_estimate"
    assert move.outputs["audit_estimate_usd"] == pytest.approx(25 * 15.4 / 3600 * 2.0)
    assert move.outputs["max_budget_usd"] == 0.2 and move.outputs["spent_usd"] > 0
    assert "estimated to cost" in move.reason and "Nothing was run on the GPU" in move.reason
    assert len(server.chat_models) == sent  # Not one episode ran.
    assert not (runs_dir / move.run_id / AUDIT_DIR / SERVING_CHECK_FILE).exists()


def test_an_audit_that_fits_the_budget_runs_and_saves_its_estimate(
    server: ScriptedVllmServer,
    adapter_dir: Path,
    hub: Path,
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    runs_dir = tmp_path / "runs"
    handlers = _handlers(server, adapter_dir, runs_dir)
    move, _ = _to_audit(server, db, handlers, runs_dir)
    db.record_decision(move.run_id, move.to_state, "approve", PERSON)
    move = resume_run(move.run_id, db, handlers, max_budget_usd=5.0, runs_dir=runs_dir)

    assert move.to_state == State.REPORT_READY
    audit = _outputs(db, move.run_id, State.AUDIT_RUN)
    assert audit["audit_estimate_usd"] == pytest.approx(25 * 15.4 / 3600 * 2.0)


def test_an_estimate_just_under_the_budget_is_allowed_and_just_over_is_not() -> None:
    run = RunContext("r", "q", max_budget_usd=1.0, spent_usd=0.6)
    assert served_run._over_budget_step(run, 0.4) is None  # Reaches the budget, does not cross.
    step = served_run._over_budget_step(run, 0.4001)
    assert step is not None and step.next_state == State.FAILED
    assert step.usage == Usage()  # Nothing was spent by refusing.


def test_a_run_with_no_budget_in_its_context_is_never_refused() -> None:
    assert served_run._over_budget_step(RunContext("r", "q"), 1e9) is None
