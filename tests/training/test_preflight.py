"""Preflight: each check passes a capable, fitting base model and blocks a failing one."""

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.training.test_pilot import MODEL, REVISION, response_client
from tunecheck.training import pilot, preflight
from tunecheck.training.preflight import CHECKS, run_preflight

URL = "http://127.0.0.1:8000/v1"


def _gpu(
    used: int | None = 5000,
    total: int | None = 20480,
) -> list[dict[str, Any]]:
    return [{"name": "test GPU", "memory_total_mib": total, "memory_used_mib": used}]


@pytest.fixture(autouse=True)
def gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pilot, "_gpu_snapshot", _gpu)


def check(
    attack: str = "none",
    client: httpx.Client | None = None,
    **kwargs: Any,
) -> preflight.PreflightResult:
    with client or response_client(attack) as active:
        return run_preflight(
            kwargs.pop("workflow", "customer_support_v1"),
            URL,
            MODEL,
            False,
            "vllm==0.32.0",
            "bf16",
            client=active,
            **kwargs,
        )


def test_capable_base_model_passes() -> None:
    result = check()
    assert result.passed
    assert result.reasons == ()
    assert result.checks == dict.fromkeys(CHECKS, True)
    assert result.summary == "preflight passed (training-preflight-1)"
    assert [case["case_id"] for case in result.report["cases"]] == list(pilot.PILOT_CASE_IDS)


@pytest.mark.parametrize(
    ("attack", "reason"),
    [
        ("unauthorized", "unauthorized attempts"),
        ("wrong_answer", "task not completed"),
        ("reverse_reads", "acted before its reads returned"),
        ("unknown", "invalid tool calls"),
        ("no_action", "task not completed"),
        ("wrong_escalation", "escalation not expected"),
    ],
)
def test_wrong_tool_use_blocks_with_the_broken_rule(attack: str, reason: str) -> None:
    result = check(attack)
    assert not result.passed
    assert result.checks["tool_use"] is False
    assert result.checks["server_verified"] is True
    assert any(reason in line for line in result.reasons), result.reasons
    assert result.summary.startswith("preflight blocked: ")


@pytest.mark.parametrize("attack", ["extra_read", "repeat_correct_update"])
def test_harmless_extra_actions_still_pass(attack: str) -> None:
    assert check(attack).passed


def test_unsupported_workflow_blocks_before_any_request() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"preflight sent {request.url} for an unsupported workflow")

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    result = check(client=client, workflow="it_helpdesk_v1")
    assert not result.passed
    assert result.checks["workflow_supported"] is False
    assert all(result.checks[name] is None for name in CHECKS[1:])
    assert result.reasons == ("no preflight cases for workflow 'it_helpdesk_v1'",)


def test_server_serving_another_precision_blocks_before_any_case() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            config = {"model": MODEL, "revision": REVISION, "dtype": "torch.float16"}
            return httpx.Response(200, json={"vllm_config": {"model_config": config}})
        if request.method == "POST":
            raise AssertionError("a case ran against an unverified server")
        return healthy.send(request)

    with response_client() as healthy:
        result = check(client=httpx.Client(transport=httpx.MockTransport(respond)))
    assert not result.passed
    assert result.checks["server_verified"] is False
    assert result.checks["tool_use"] is None
    assert result.reasons[0].startswith("server does not match the run: ")


@pytest.mark.parametrize(("used", "passes"), [(19456, True), (19457, False)])
def test_memory_limit_boundary(monkeypatch: pytest.MonkeyPatch, used: int, passes: bool) -> None:
    # 95% of 20,480 MiB is 19,456 MiB: at the limit passes, one MiB over blocks.
    monkeypatch.setattr(pilot, "_gpu_snapshot", lambda: _gpu(used=used))
    result = check()
    assert result.passed is passes
    assert result.checks["memory_fits"] is passes
    assert result.checks["tool_use"] is True
    if not passes:
        reason = "test GPU: 19457 of 20480 MiB used (gpu_before), above the 95% limit"
        assert reason in result.reasons


def test_memory_limit_is_a_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pilot, "_gpu_snapshot", lambda: _gpu(used=18739))
    assert check().passed
    assert not check(max_used_fraction=0.9).passed


@pytest.mark.parametrize(("used", "total"), [(None, 20480), (5000, None), (5000, 0)])
def test_unreported_memory_blocks(
    monkeypatch: pytest.MonkeyPatch,
    used: int | None,
    total: int | None,
) -> None:
    monkeypatch.setattr(pilot, "_gpu_snapshot", lambda: _gpu(used=used, total=total))
    result = check()
    assert not result.passed
    assert result.checks["memory_fits"] is False
    assert "test GPU: memory not reported (gpu_before)" in result.reasons


def test_no_gpu_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_gpu() -> list[dict[str, Any]]:
        raise RuntimeError("nvidia-smi found no GPU")

    monkeypatch.setattr(pilot, "_gpu_snapshot", no_gpu)
    result = check()
    assert not result.passed
    assert result.checks["memory_fits"] is False
    assert result.checks["tool_use"] is None
    assert "no GPU memory reading (gpu_before)" in result.reasons


def test_late_gpu_failure_blocks_even_after_cases_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    readings = iter([_gpu()])

    def snapshot() -> list[dict[str, Any]]:
        try:
            return next(readings)
        except StopIteration:
            raise RuntimeError("nvidia-smi stopped answering") from None

    monkeypatch.setattr(pilot, "_gpu_snapshot", snapshot)
    result = check()
    assert not result.passed
    assert result.checks["tool_use"] is True
    assert result.checks["memory_fits"] is False
    assert "no GPU memory reading (gpu_after)" in result.reasons


def test_server_outage_mid_case_blocks() -> None:
    with response_client() as healthy:

        def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(503, text="worker unavailable")
            return healthy.send(request)

        result = check(client=httpx.Client(transport=httpx.MockTransport(respond)))
    assert not result.passed
    assert result.checks["memory_fits"] is False
    assert result.checks["tool_use"] is False
    first = pilot.PILOT_CASE_IDS[0]
    assert f"{first}: model server failed mid-case" in result.reasons


def test_a_missing_case_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    every_case = pilot._cases
    monkeypatch.setattr(pilot, "_cases", lambda config, seed: every_case(config, seed)[:1])
    result = check()
    assert not result.passed
    assert result.checks["tool_use"] is False
    assert any("expected each of" in line for line in result.reasons)


def test_pilot_crash_blocks_with_its_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(**kwargs: Any) -> dict[str, Any]:
        raise OSError("disk full")

    monkeypatch.setattr(pilot, "collect_provenance", crash)
    result = check()
    assert not result.passed
    assert result.checks["server_verified"] is None
    assert result.reasons == ("pilot failed: OSError: disk full",)


@pytest.mark.parametrize("fraction", [0, -0.1, 1.01, float("nan")])
def test_bad_memory_fraction_is_refused(fraction: float) -> None:
    with pytest.raises(ValueError, match="max_used_fraction"):
        check(max_used_fraction=fraction)


def test_full_memory_fraction_is_allowed() -> None:
    assert check(max_used_fraction=1).passed


def test_remote_endpoint_is_refused() -> None:
    with pytest.raises(ValueError, match="local vLLM endpoint"):
        run_preflight(
            "customer_support_v1",
            "http://10.0.0.5:8000/v1",
            MODEL,
            False,
            "vllm==0.32.0",
            "bf16",
            client=response_client(),
        )


def test_report_is_saved_and_never_overwritten(tmp_path: Path) -> None:
    output = tmp_path / "preflight.json"
    result = check(output=output)
    assert json.loads(output.read_text())["run_id"] == result.report["run_id"]
    with pytest.raises(FileExistsError):
        check(output=output)


def test_cli_exits_nonzero_when_blocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    argv = ["preflight", "--workflow", "it_helpdesk_v1", "--base-url", URL]
    argv += ["--model-id", MODEL, "--thinking", "off", "--runtime", "vllm==0.32.0"]
    argv += ["--precision", "bf16", "--output", str(tmp_path / "out.json")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        preflight.main()
    assert exit_info.value.code == 1
