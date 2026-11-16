"""Audit arms are built only from a verified server, and differ only in the model id."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from tunecheck.contracts import Suite, content_hash
from tunecheck.sandbox import compare, load_draft_suite, load_seed_state, load_workflow
from tunecheck.training.audit_serving import (
    ServingNotVerifiedError,
    prepare_audit_arms,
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
        self.client = httpx.Client(transport=httpx.MockTransport(self._respond))

    def _respond(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": self.version})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": self.models})
        if request.url.path == "/server_info":
            body = {"vllm_config": {"model_config": self.model_config}}
            return httpx.Response(200, json=body)
        self.chat_requests.append(json.loads(request.content))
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
