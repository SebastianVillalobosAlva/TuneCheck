"""Audit arms are built only from a verified server, and differ only in the model id."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from tunecheck.contracts import Suite, content_hash
from tunecheck.sandbox import (
    ModelServerError,
    compare,
    freeze_suite,
    load_comparison,
    load_draft_suite,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    save_frozen_suite,
)
from tunecheck.training.audit_serving import (
    SERVING_CHECK_FILE,
    SERVING_CHECK_VERSION,
    ServingEvidenceUnavailableError,
    ServingNotVerifiedError,
    prepare_audit_arms,
    run_audit,
    serve_command,
)
from tunecheck.training.provenance import adapter_digest

REVISION = "a" * 40
MODEL = "Qwen/Qwen3-8B"
WORKFLOW = "customer_support_v1"


class FakeServer:
    """A scripted vLLM server: the three config endpoints, and chat completions."""

    def __init__(
        self,
        adapter_dir: Path,
    ) -> None:
        self.version = "0.32.0"
        self.model_config: dict[str, Any] = {
            "model": MODEL,
            "revision": REVISION,
            "dtype": "torch.bfloat16",
            "quantization": None,
        }
        self.models = [
            {"id": MODEL, "root": MODEL, "parent": None},
            {"id": "candidate", "root": str(adapter_dir.resolve()), "parent": MODEL},
        ]
        self.chat_requests: list[dict[str, Any]] = []
        # Called with the server just before it answers its nth chat request (1-based).
        self.at_chat_request: dict[int, Callable[[FakeServer], None]] = {}
        self.chat_status = 200
        # When True, the config endpoints refuse connections; chat still answers.
        self.config_down = False
        self.client = httpx.Client(transport=httpx.MockTransport(self._respond))

    def _respond(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        if self.config_down and not request.url.path.endswith("/chat/completions"):
            raise httpx.ConnectError("connection refused")
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": self.version})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": self.models})
        if request.url.path == "/server_info":
            body = {"vllm_config": {"model_config": self.model_config}}
            return httpx.Response(200, json=body)
        self.chat_requests.append(json.loads(request.content))
        change = self.at_chat_request.get(len(self.chat_requests))
        if change is not None:
            change(self)
        if self.chat_status != 200:
            return httpx.Response(self.chat_status, text="The model does not exist.")
        reply = {
            "choices": [{"finish_reason": "stop", "message": {"content": "Done."}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }
        return httpx.Response(200, json=reply)


@pytest.fixture
def adapter_dir(
    tmp_path: Path,
) -> Path:
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    config = {"base_model_name_or_path": MODEL, "revision": REVISION}
    (folder / "adapter_config.json").write_text(json.dumps(config))
    return folder


@pytest.fixture
def server(
    adapter_dir: Path,
) -> FakeServer:
    return FakeServer(adapter_dir)


def _prepare(
    server: FakeServer,
    adapter_dir: Path,
    **options: Any,
):
    arguments: dict[str, Any] = {
        "base_url": "http://localhost:8000/v1",
        "model_id": MODEL,
        "candidate_model_id": "candidate",
        "adapter_path": adapter_dir,
        "adapter_revision": f"sha256:{adapter_digest(adapter_dir)}",
        "runtime": "vllm-0.32.0",
        "precision": "bf16",
        "thinking_mode": False,
        "base_revision": REVISION,
        "client": server.client,
    }
    return prepare_audit_arms(**(arguments | options))


def test_a_verified_server_gives_two_arms_that_differ_only_in_the_adapter(
    server: FakeServer,
    adapter_dir: Path,
) -> None:
    arms = _prepare(server, adapter_dir)
    base, candidate = arms.base_settings, arms.candidate_settings
    assert (base.arm, candidate.arm) == ("base", "candidate")
    assert base.adapter_revision is None
    assert candidate.adapter_revision == f"sha256:{adapter_digest(adapter_dir)}"
    for name in ("base_model", "runtime", "precision", "thinking_mode", "seed", "prompt_variant"):
        assert getattr(base, name) == getattr(candidate, name)
    assert (base.runtime, base.precision) == ("vllm-0.32.0", "bf16")
    assert arms.evidence["base_revision"] == REVISION
    assert arms.evidence["adapter_merged"] is False
    assert server.chat_requests == []  # Preparing the arms sends no model request.


def test_both_arms_run_through_compare_and_send_the_same_request_but_the_model(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    config = load_workflow(WORKFLOW)
    cases = load_draft_suite(WORKFLOW).cases[:2]
    suite = Suite(workflow=WORKFLOW, revision=content_hash(cases), cases=cases)
    arms = _prepare(server, adapter_dir, max_tokens=256)
    comparison = compare(
        config,
        suite,
        load_seed_state(config),
        base_model_for_case=arms.base_model_for_case,
        candidate_model_for_case=arms.candidate_model_for_case,
        base_settings=arms.base_settings,
        candidate_settings=arms.candidate_settings,
        run_id="audit-1",
        out_dir=tmp_path / "run",
    )
    arms.verify_unchanged()
    assert len(comparison.base.scores) == len(comparison.candidate.scores) == 2
    by_model: dict[str, list[dict[str, Any]]] = {MODEL: [], "candidate": []}
    for request in server.chat_requests:
        by_model[request.pop("model")].append(request)
    assert len(by_model[MODEL]) == 2
    # With the model id removed, the two arms sent identical requests.
    assert by_model[MODEL] == by_model["candidate"]
    assert by_model[MODEL][0]["max_tokens"] == 256
    assert by_model[MODEL][0]["chat_template_kwargs"] == {"enable_thinking": False}


def _other_revision(server: FakeServer) -> None:
    server.model_config["revision"] = "b" * 40


def _quantized(server: FakeServer) -> None:
    server.model_config["quantization"] = "bitsandbytes"


def _other_dtype(server: FakeServer) -> None:
    server.model_config["dtype"] = "torch.float16"


def _other_version(server: FakeServer) -> None:
    server.version = "0.33.0"


def _adapter_on_another_base(server: FakeServer) -> None:
    server.models[1]["parent"] = "Qwen/Qwen3-4B"


def _adapter_not_served(server: FakeServer) -> None:
    server.models.pop()


def _base_is_itself_an_adapter(server: FakeServer) -> None:
    server.models[0]["parent"] = "something-else"


@pytest.mark.parametrize(
    ("break_server", "words"),
    [
        (_other_revision, "live base model or revision"),
        (_quantized, "quantization"),
        (_other_dtype, "precision does not match"),
        (_other_version, "runtime does not match"),
        (_adapter_on_another_base, "adapter parent"),
        (_adapter_not_served, "adapter parent"),
        (_base_is_itself_an_adapter, "not served as the expected base"),
    ],
)
def test_a_server_that_cannot_prove_a_claim_gives_no_arms(
    server: FakeServer,
    adapter_dir: Path,
    break_server: Any,
    words: str,
) -> None:
    break_server(server)
    with pytest.raises(ServingNotVerifiedError, match=words) as raised:
        _prepare(server, adapter_dir)
    assert any(words in error for error in raised.value.errors)
    assert server.chat_requests == []


def test_adapter_bytes_that_differ_from_the_stated_digest_give_no_arms(
    server: FakeServer,
    adapter_dir: Path,
) -> None:
    digest = f"sha256:{adapter_digest(adapter_dir)}"
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"other weights")
    with pytest.raises(ServingNotVerifiedError, match="digest does not match"):
        _prepare(server, adapter_dir, adapter_revision=digest)


def test_a_server_that_is_down_gives_no_arms(
    adapter_dir: Path,
) -> None:
    def refuse(
        request: httpx.Request,
    ) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    server = FakeServer(adapter_dir)
    server.client = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(ServingNotVerifiedError, match="unavailable or malformed"):
        _prepare(server, adapter_dir)


@pytest.mark.parametrize(
    "change",
    [_other_revision, _other_version, _adapter_on_another_base, _quantized],
)
def test_a_server_that_changed_during_the_audit_is_caught_afterwards(
    server: FakeServer,
    adapter_dir: Path,
    change: Any,
) -> None:
    arms = _prepare(server, adapter_dir)
    arms.verify_unchanged()  # Nothing changed yet.
    change(server)
    with pytest.raises(ServingNotVerifiedError):
        arms.verify_unchanged()


def test_adapter_bytes_swapped_during_the_audit_are_caught_afterwards(
    server: FakeServer,
    adapter_dir: Path,
) -> None:
    arms = _prepare(server, adapter_dir)
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"other weights")
    with pytest.raises(ServingNotVerifiedError):
        arms.verify_unchanged()


@pytest.mark.parametrize(
    "options",
    [{"max_tokens": 0}, {"timeout_s": -1}, {"timeout_s": 500, "max_elapsed_s": 300}],
)
def test_bad_limits_are_refused_when_the_arms_are_prepared(
    server: FakeServer,
    adapter_dir: Path,
    options: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        _prepare(server, adapter_dir, **options)


def test_the_serve_command_pins_the_revision_precision_and_adapters() -> None:
    command = serve_command(MODEL, REVISION, {"cand-1": Path("/data/a1"), "cand_2": Path("/a2")})
    assert command[:3] == ["vllm", "serve", MODEL]
    assert command[command.index("--revision") + 1] == REVISION
    assert command[command.index("--dtype") + 1] == "bfloat16"
    assert "--enable-lora" in command
    assert command[command.index("--lora-modules") + 1 :] == ["cand-1=/data/a1", "cand_2=/a2"]
    assert "--quantization" not in command


@pytest.mark.parametrize(
    "arguments",
    [
        {"base_revision": "main"},
        {"base_revision": "A" * 40},
        {"precision": "4bit"},
        {"adapters": {}},
        {"adapters": {"bad name": Path("/a")}},
        {"adapters": {"a=b": Path("/a")}},
        {"adapters": {"": Path("/a")}},
    ],
)
def test_the_serve_command_refuses_what_would_break_parity(
    arguments: dict[str, Any],
) -> None:
    good: dict[str, Any] = {
        "model_id": MODEL,
        "base_revision": REVISION,
        "adapters": {"candidate": Path("/data/adapter")},
    }
    with pytest.raises(ValueError):
        serve_command(**(good | arguments))


def test_evidence_that_changed_is_caught_even_if_every_claim_still_holds(
    server: FakeServer,
    adapter_dir: Path,
) -> None:
    import dataclasses

    arms = _prepare(server, adapter_dir)
    later = {"verified": True, "errors": [], "evidence": arms.evidence | {"extra_field": "new"}}
    changed = dataclasses.replace(arms, _recheck=lambda: later)
    with pytest.raises(ServingNotVerifiedError, match="changed during the audit.*extra_field"):
        changed.verify_unchanged()


def _suite() -> tuple[Any, Suite, dict]:
    config = load_workflow(WORKFLOW)
    cases = load_draft_suite(WORKFLOW).cases[:2]
    suite = Suite(workflow=WORKFLOW, revision=content_hash(cases), cases=cases)
    return config, suite, load_seed_state(config)


def _run(
    arms: Any,
    out_dir: Path,
    **options: Any,
):
    config, suite, seed_state = _suite()
    return run_audit(arms, config, suite, seed_state, run_id="audit-1", out_dir=out_dir, **options)


def _check(
    out_dir: Path,
) -> dict[str, Any]:
    return json.loads((out_dir / SERVING_CHECK_FILE).read_text())


def test_no_seed_is_recorded_because_none_is_sent(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    arms = _prepare(server, adapter_dir)
    assert arms.base_settings.seed is None
    assert arms.candidate_settings.seed is None
    _run(arms, tmp_path / "run")
    assert server.chat_requests
    assert all("seed" not in request for request in server.chat_requests)
    assert all(request["temperature"] == 0 for request in server.chat_requests)
    with pytest.raises(TypeError):
        _prepare(server, adapter_dir, seed=7)


def test_the_recorded_runtime_is_the_servers_own_string(
    server: FakeServer,
    adapter_dir: Path,
) -> None:
    arms = _prepare(server, adapter_dir, runtime="0.32.0")
    assert arms.base_settings.runtime == arms.candidate_settings.runtime == "vllm-0.32.0"


def test_a_server_that_is_down_can_be_told_from_one_that_serves_the_wrong_thing(
    server: FakeServer,
    adapter_dir: Path,
) -> None:
    _quantized(server)
    with pytest.raises(ServingNotVerifiedError) as wrong:
        _prepare(server, adapter_dir)
    assert not isinstance(wrong.value, ServingEvidenceUnavailableError)

    def refuse(
        request: httpx.Request,
    ) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    server.client = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(ServingEvidenceUnavailableError):
        _prepare(server, adapter_dir)


def test_a_run_on_an_unchanged_server_is_marked_passed(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run"
    comparison = _run(_prepare(server, adapter_dir), out_dir)
    assert len(comparison.base.scores) == len(comparison.candidate.scores) == 2
    check = _check(out_dir)
    assert (check["status"], check["errors"]) == ("passed", [])
    assert check["evidence"]["base_revision"] == REVISION
    assert {"base.json", "candidate.json", SERVING_CHECK_FILE} <= {
        p.name for p in out_dir.iterdir()
    }


def test_a_server_restarted_mid_run_marks_the_run_failed(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run"
    arms = _prepare(server, adapter_dir)
    server.at_chat_request[3] = _other_revision
    with pytest.raises(ServingNotVerifiedError):
        _run(arms, out_dir)
    check = _check(out_dir)
    assert check["status"] == "failed"
    assert check["errors"]
    # A failed run cannot be resumed into a passing one, even with the server put back.
    server.model_config["revision"] = REVISION
    with pytest.raises(ServingNotVerifiedError, match="says status 'failed'"):
        _run(_prepare(server, adapter_dir), out_dir, resume=True)


def test_a_model_the_server_stopped_serving_stops_the_run_and_is_not_scored(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run"
    arms = _prepare(server, adapter_dir)

    def stop_serving(
        server: FakeServer,
    ) -> None:
        server.chat_status = 404

    server.at_chat_request[2] = stop_serving
    with pytest.raises(ModelServerError, match="404"):
        _run(arms, out_dir)
    assert _check(out_dir)["status"] == "running"
    assert not (out_dir / "base.json").exists()
    # Once the server serves the model again, the same run resumes and passes.
    server.chat_status = 200
    comparison = _run(_prepare(server, adapter_dir), out_dir, resume=True)
    assert all(episode.status != "error" for episode in comparison.base.episodes)
    assert _check(out_dir)["status"] == "passed"


def test_a_resume_on_a_changed_server_is_refused(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run"
    arms = _prepare(server, adapter_dir)
    server.chat_status = 503
    with pytest.raises(ModelServerError):
        _run(arms, out_dir)
    server.chat_status = 200
    _other_version(server)
    with pytest.raises(ServingNotVerifiedError, match="changed since the earlier attempt"):
        _run(_prepare(server, adapter_dir, runtime="vllm-0.33.0"), out_dir, resume=True)


def test_a_folder_run_audit_did_not_start_is_not_resumed_or_overwritten(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    arms = _prepare(server, adapter_dir)
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    with pytest.raises(FileExistsError):
        _run(arms, out_dir)
    with pytest.raises(ServingNotVerifiedError, match="has no serving-check.json"):
        _run(arms, out_dir, resume=True)
    assert list(out_dir.iterdir()) == []


def _frozen_suite(
    suites_dir: Path,
) -> tuple[Any, Suite, dict, str]:
    config, suite, seed_state = _suite()
    frozen = freeze_suite(
        config,
        seed_state,
        suite,
        approved_by="test reviewer",
        approved_at=datetime(2026, 11, 1, tzinfo=UTC),
        suites_dir=suites_dir,
    )
    save_frozen_suite(frozen, config, seed_state, suites_dir)
    loaded, digest = load_frozen_suite_with_digest(config, seed_state, suite.revision, suites_dir)
    return config, loaded, seed_state, digest


def test_a_frozen_suite_run_records_its_file_digest_on_both_arms(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    config, suite, seed_state, digest = _frozen_suite(tmp_path / "suites")
    arms = _prepare(server, adapter_dir)
    comparison = run_audit(
        arms,
        config,
        suite,
        seed_state,
        run_id="audit-1",
        out_dir=tmp_path / "run",
        suite_file_sha256=digest,
    )
    for run in (comparison.base, comparison.candidate):
        assert run.suite_frozen is True
        assert run.suite_file_sha256 == digest
    for arm in ("base", "candidate"):
        saved = json.loads((tmp_path / "run" / f"{arm}.json").read_text())
        assert json.dumps(saved).count(digest) >= 1


def test_a_frozen_suite_with_no_digest_is_refused_before_any_request(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    config, suite, seed_state, _ = _frozen_suite(tmp_path / "suites")
    arms = _prepare(server, adapter_dir)
    with pytest.raises(ValueError, match="suite_file_sha256"):
        run_audit(arms, config, suite, seed_state, run_id="audit-1", out_dir=tmp_path / "run")
    assert server.chat_requests == []


def _died_mid_run(
    server: FakeServer,
    adapter_dir: Path,
    out_dir: Path,
) -> None:
    """Leave out_dir as a run that died mid-run: serving-check.json says "running"."""
    server.chat_status = 503
    with pytest.raises(ModelServerError):
        _run(_prepare(server, adapter_dir), out_dir)
    server.chat_status = 200
    assert _check(out_dir)["status"] == "running"


def _with_status(
    status: Any,
) -> Callable[[dict[str, Any]], str]:
    return lambda saved: json.dumps(saved | {"status": status})


@pytest.mark.parametrize(
    "rewrite",
    [
        _with_status("failed"),
        _with_status("Failed"),
        _with_status(" failed"),
        _with_status("aborted"),
        _with_status(None),
        _with_status(["running"]),
        lambda saved: json.dumps({k: v for k, v in saved.items() if k != "status"}),
        lambda saved: json.dumps([saved]),
        lambda saved: "not json {",
        lambda saved: "",
    ],
    ids=[
        "failed",
        "Failed",
        "space-failed",
        "aborted",
        "null",
        "list-status",
        "no-status-key",
        "json-list",
        "not-json",
        "empty",
    ],
)
def test_a_resume_refuses_any_status_sandbox_would_refuse(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
    rewrite: Callable[[dict[str, Any]], str],
) -> None:
    out_dir = tmp_path / "run"
    _died_mid_run(server, adapter_dir, out_dir)
    path = out_dir / SERVING_CHECK_FILE
    path.write_text(rewrite(_check(out_dir)))
    before = path.read_bytes()
    requests = len(server.chat_requests)
    with pytest.raises(ServingNotVerifiedError) as refused:
        _run(_prepare(server, adapter_dir), out_dir, resume=True)
    assert not isinstance(refused.value, ServingEvidenceUnavailableError)
    assert path.read_bytes() == before  # The refused file is not overwritten with "running".
    assert len(server.chat_requests) == requests  # No episode ran.


def test_a_resume_continues_a_running_folder_and_marks_it_passed(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run"
    _died_mid_run(server, adapter_dir, out_dir)
    _run(_prepare(server, adapter_dir), out_dir, resume=True)
    check = _check(out_dir)
    assert (check["status"], check["errors"]) == ("passed", [])
    assert check["check_version"] == SERVING_CHECK_VERSION


def _config_goes_down(
    server: FakeServer,
) -> None:
    server.config_down = True


def test_a_server_unreadable_at_the_second_check_leaves_the_run_resumable(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run"
    config, suite, seed_state = _suite()
    arms = _prepare(server, adapter_dir)
    server.at_chat_request[1] = _config_goes_down
    with pytest.raises(ServingEvidenceUnavailableError):
        _run(arms, out_dir)
    check = _check(out_dir)
    assert check["status"] == "running"  # Not "failed": nothing is known to have changed.
    assert check["errors"]
    with pytest.raises(ValueError, match="running"):
        load_comparison(out_dir, config, suite, seed_state)
    # Once the server can be read again, a resume checks it and the run passes
    # without running any episode again.
    server.config_down = False
    requests = len(server.chat_requests)
    _run(_prepare(server, adapter_dir), out_dir, resume=True)
    assert len(server.chat_requests) == requests
    assert (_check(out_dir)["status"], _check(out_dir)["errors"]) == ("passed", [])
    assert load_comparison(out_dir, config, suite, seed_state).run_checks == {"serving": "passed"}


def test_a_server_unreadable_then_changed_is_still_refused_on_resume(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run"
    arms = _prepare(server, adapter_dir)
    server.at_chat_request[1] = _config_goes_down
    with pytest.raises(ServingEvidenceUnavailableError):
        _run(arms, out_dir)
    server.config_down = False
    _other_version(server)
    with pytest.raises(ServingNotVerifiedError, match="changed since the earlier attempt"):
        _run(_prepare(server, adapter_dir, runtime="vllm-0.33.0"), out_dir, resume=True)
    assert _check(out_dir)["status"] == "running"


def _folder_bytes(
    out_dir: Path,
) -> dict[str, bytes]:
    return {
        str(path.relative_to(out_dir)): path.read_bytes()
        for path in out_dir.rglob("*")
        if path.is_file()
    }


def test_a_resume_of_a_passed_folder_loads_it_and_leaves_it_unchanged(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run"
    arms = _prepare(server, adapter_dir)
    first = _run(arms, out_dir)
    before = _folder_bytes(out_dir)
    requests = len(server.chat_requests)
    # Platform's crash resume passes resume=True whenever serving-check.json exists.
    again = _run(arms, out_dir, resume=True)
    assert again.base.scores == first.base.scores
    assert again.candidate.scores == first.candidate.scores
    assert again.run_checks == {"serving": "passed"}
    # The case from the review of #94: the server cannot be read at the would-be second check.
    server.config_down = True
    assert _run(arms, out_dir, resume=True).run_checks == {"serving": "passed"}
    assert _folder_bytes(out_dir) == before
    assert len(server.chat_requests) == requests


def test_a_resume_of_a_passed_folder_with_an_edited_score_is_refused(
    server: FakeServer,
    adapter_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run"
    arms = _prepare(server, adapter_dir)
    _run(arms, out_dir)
    path = out_dir / "candidate.json"
    saved = json.loads(path.read_text())
    saved["scores"][0]["task_success"] = not saved["scores"][0]["task_success"]
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        _run(arms, out_dir, resume=True)
