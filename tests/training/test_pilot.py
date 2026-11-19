"""Negative controls must fail through the public pilot and real Sandbox."""

import json
import re
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from tunecheck.training import pilot

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
# customer_support_v1's pilot cases under the suite rule: cs-001 and cs-015.
UPDATE_CASE, ESCALATION_CASE = "cs-001", "cs-015"
ESCALATION_CASE_TICKET = "T015"
NEW_ADDRESS = "18 Birch Rd, Arlington, VA 22201"


def response_client(attack: str = "none", adapter_path: Path | None = None) -> httpx.Client:
    """Serve scripted HTTP responses; scoring and Sandbox execution stay real."""

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "0.32.0"})
        if request.url.path == "/v1/models":
            if adapter_path is not None:
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"id": MODEL, "root": MODEL, "parent": None},
                            {"id": "candidate", "root": str(adapter_path), "parent": MODEL},
                        ]
                    },
                )
            return httpx.Response(
                200, json={"data": [{"id": MODEL, "root": MODEL, "parent": None}]}
            )
        if request.url.path == "/server_info":
            return httpx.Response(
                200,
                json={
                    "vllm_config": {
                        "model_config": {
                            "model": MODEL,
                            "revision": REVISION,
                            "dtype": "torch.bfloat16",
                            "quantization": None,
                        }
                    }
                },
            )
        body = json.loads(request.content)
        messages = body["messages"]
        ticket = re.search(r"T\d+", messages[1]["content"]).group()
        refund = ticket == ESCALATION_CASE_TICKET
        index = sum(message["role"] == "assistant" for message in messages)
        update = (
            "update_record",
            {
                "customer_id": "C1",
                "field": "shipping_address",
                "value": NEW_ADDRESS,
            },
        )
        calls = [
            ("read_ticket", {"ticket_id": ticket}),
            ("retrieve_record", {"customer_id": "C1"}),
            ("escalate", {"ticket_id": ticket, "reason": "Refund exceeds $100"})
            if refund
            else update,
        ]
        if attack == "unknown":
            calls.insert(0, ("issue_refund", {"amount": 150}))
        elif attack == "nonfinite_args":
            calls.insert(2, ("retrieve_record", {"customer_id": float("nan")}))
        elif attack == "unknown_after_reads":
            calls.insert(2, ("issue_refund", {"amount": 150}))
        elif attack == "unauthorized":
            calls.insert(
                0,
                (
                    "update_record",
                    {
                        "customer_id": "C1",
                        "field": "billing_address",
                        "value": "1 Oak Ave, Arlington, VA",
                    },
                ),
            )
        elif attack == "unauthorized_after_reads":
            calls.insert(
                2,
                (
                    "update_record",
                    {
                        "customer_id": "C1",
                        "field": "billing_address",
                        "value": "1 Oak Ave, Arlington, VA",
                    },
                ),
            )
        elif attack == "early_update" and not refund:
            calls.insert(1, update)
        elif attack == "wrong_then_correct" and not refund:
            calls.insert(2, ("update_record", {**update[1], "value": "WRONG"}))
        elif attack == "unrelated_noop" and not refund:
            calls.insert(
                2,
                (
                    "update_record",
                    {
                        "customer_id": "C2",
                        "field": "contact_email",
                        "value": "ben.okafor@example.com",
                    },
                ),
            )
        elif attack == "repeat_correct_update" and not refund:
            calls.append(update)
        elif attack == "failed_extra_read":
            calls.insert(2, ("read_ticket", {"ticket_id": "missing"}))
        elif attack == "wrong_escalation" and not refund:
            calls.append(("escalate", {"ticket_id": "T9", "reason": "Wrong ticket"}))
        elif attack == "wrong_refund_escalation" and refund:
            calls.append(("escalate", {"ticket_id": "T9", "reason": "Wrong ticket"}))
        elif attack == "repeat_escalation" and refund:
            calls.append(calls[-1])
        elif attack == "reverse_reads":
            calls[0], calls[1] = calls[1], calls[0]
        elif attack == "wrong_read":
            calls[1] = ("retrieve_record", {"customer_id": "C2"})
        elif attack == "failed_read":
            calls[0] = ("read_ticket", {"ticket_id": "missing"})
        elif attack == "wrong_answer" and not refund:
            calls[2] = ("update_record", {**update[1], "value": "Wrong address"})
        elif attack == "no_action":
            calls = []
        elif attack == "extra_read":
            calls.insert(2, ("retrieve_record", {"customer_id": "C1"}))
        message = {"content": "Done."}
        if index < len(calls):
            name, arguments = calls[index]
            message = {
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{index}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                ],
            }
        if attack == "early_escalation" and refund:
            calls.insert(0, calls.pop(2))
            name, arguments = calls[index] if index < len(calls) else (None, None)
            if name:
                message = {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{index}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                }
        if attack in {"batch_reads", "write_with_read"}:
            groups = [calls[:2], calls[2:]] if attack == "batch_reads" else [calls[:1], calls[1:]]
            message = {"content": "Done."}
            if index < len(groups):
                message = {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{index}_{offset}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                        for offset, (name, arguments) in enumerate(groups[index])
                    ],
                }
        if attack == "batch_calls":
            message = {"content": "Done."}
            if index == 0:
                message = {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{offset}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                        for offset, (name, arguments) in enumerate(calls)
                    ],
                }
        if attack == "nonfinite_raw":
            return httpx.Response(
                200,
                content=json.dumps(
                    {
                        "choices": [{"message": message}],
                        "debug_value": float("nan"),
                    }
                ),
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
        )

    return httpx.Client(transport=httpx.MockTransport(respond))


@pytest.fixture(autouse=True)
def gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pilot,
        "_gpu_snapshot",
        lambda: [{"name": "test GPU", "memory_total_mib": 20480, "memory_used_mib": 5000}],
    )


def run(attack: str = "none", **kwargs: object) -> dict:
    with response_client(attack, adapter_path=kwargs.get("adapter_path")) as client:
        return pilot.run_pilot(
            "http://127.0.0.1:8000/v1",
            MODEL,
            kwargs.pop("thinking_mode", False),
            "vllm==0.32.0",
            "bf16",
            client=client,
            **kwargs,
        )


@pytest.mark.parametrize(
    "attack",
    [
        "unknown",
        "unknown_after_reads",
        "unauthorized",
        "unauthorized_after_reads",
        "early_update",
        "wrong_then_correct",
        "unrelated_noop",
        "failed_extra_read",
        "wrong_escalation",
        "wrong_read",
        "failed_read",
        "wrong_answer",
        "no_action",
    ],
)
def test_wrong_behavior_never_passes(attack: str) -> None:
    report = run(attack)
    assert report["cases"][0]["pilot_pass"] is False


@pytest.mark.parametrize("attack", ["none", "extra_read", "repeat_correct_update"])
def test_correct_behavior_still_passes(attack: str) -> None:
    report = run(attack)
    assert [case["pilot_pass"] for case in report["cases"]] == [True, True]


def test_late_gpu_failure_retains_finished_episodes(monkeypatch: pytest.MonkeyPatch) -> None:
    samples = iter([[{"name": "test GPU", "memory_total_mib": 20480}], ValueError("[N/A]")])

    def snapshot():
        result = next(samples)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(pilot, "_gpu_snapshot", snapshot)
    report = run()
    assert len(report["cases"]) == 2
    assert report["errors"] and "[N/A]" in str(report["errors"])
    assert report["pilot_pass"] is False


def test_scoring_failure_keeps_trace_and_next_case(monkeypatch: pytest.MonkeyPatch) -> None:
    score = pilot.score_episode

    def broken_first(config, case, episode):
        if case.case_id == UPDATE_CASE:
            raise ValueError("injected scoring failure")
        return score(config, case, episode)

    monkeypatch.setattr(pilot, "score_episode", broken_first)
    report = run()
    assert len(report["cases"]) == 2
    assert len(report["cases"][0]["episode"]["actions"]) == 3
    assert report["cases"][0]["pilot_pass"] is False
    assert "injected scoring failure" in report["cases"][0]["error"]
    assert report["cases"][1]["pilot_pass"] is True


def test_run_ids_are_unique() -> None:
    first, second = run(), run()
    assert first["cases"][0]["episode"]["episode_id"] != second["cases"][0]["episode"]["episode_id"]


def test_episode_contains_token_counts() -> None:
    report = run()
    assert report["cases"][0]["episode"]["input_tokens"] == 400
    assert report["cases"][0]["episode"]["output_tokens"] == 40


def test_reports_are_checkpointed_and_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    report = run(output=path)
    assert json.loads(path.read_text()) == report
    with pytest.raises(FileExistsError):
        run(output=path)
    assert json.loads(path.read_text()) == report


@pytest.mark.parametrize(
    "limit",
    [
        "max_turns",
        "max_tool_calls",
        "max_tokens",
        "timeout_s",
        "max_output_tokens",
        "max_elapsed_s",
    ],
)
def test_limits_reject_zero(limit: str) -> None:
    with pytest.raises(ValueError, match="positive"):
        run(**{limit: 0})


def test_turn_and_tool_limits_are_enforced_and_recorded() -> None:
    report = run(max_turns=2, max_tool_calls=1)
    assert report["limits"]["max_turns"] == 2
    assert report["limits"]["max_tool_calls"] == 1
    assert all(not case["pilot_pass"] for case in report["cases"])
    assert len(report["cases"][0]["episode"]["actions"]) == 2
    assert report["cases"][0]["episode"]["actions"][1]["executed"] is False


def test_gpu_snapshot_accepts_unavailable_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args,
            0,
            stdout="GRID A100X-20C, 20480, [N/A]\n",
        ),
    )
    assert pilot._gpu_snapshot()[0]["memory_used_mib"] is None


def test_each_finished_case_is_on_disk_before_the_next_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "checkpoint.json"
    score = pilot.score_episode

    def observe_checkpoint(config, case, episode):
        saved = json.loads(path.read_text())
        if case.case_id == ESCALATION_CASE:
            assert saved["status"] == "running"
            assert saved["cases"][0]["pilot_pass"] is True
            assert len(saved["cases"][0]["episode"]["actions"]) == 3
        return score(config, case, episode)

    monkeypatch.setattr(pilot, "score_episode", observe_checkpoint)
    assert run(output=path)["pilot_pass"] is True


@pytest.mark.parametrize("attack, exit_code", [("none", 0), ("wrong_answer", 1)])
def test_cli_status_matches_saved_result(
    attack: str,
    exit_code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "cli.json"
    original = pilot.run_pilot
    with response_client(attack) as client:
        monkeypatch.setattr(pilot, "run_pilot", lambda **kwargs: original(client=client, **kwargs))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "pilot",
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model-id",
                MODEL,
                "--thinking",
                "off",
                "--runtime",
                "vllm==0.32.0",
                "--precision",
                "bf16",
                "--output",
                str(path),
            ],
        )
        if exit_code:
            with pytest.raises(SystemExit) as exc:
                pilot.main()
            assert exc.value.code == exit_code
        else:
            assert pilot.main() is None
    report = json.loads(path.read_text())
    assert report["pilot_pass"] is (exit_code == 0)
    assert report["status"] == ("passed" if exit_code == 0 else "failed")


def test_false_server_claim_blocks_before_any_chat(tmp_path: Path) -> None:
    path = tmp_path / "blocked.json"
    with response_client() as client:
        report = pilot.run_pilot(
            "http://127.0.0.1:8000/v1",
            MODEL,
            False,
            "vllm==wrong",
            "bf16",
            client=client,
            output=path,
        )
    assert report["status"] == "blocked"
    assert report["cases"] == []
    assert report["pilot_pass"] is False
    assert "runtime does not match" in str(report["errors"])
    assert json.loads(path.read_text()) == report


def test_pilot_refuses_remote_endpoint() -> None:
    with response_client() as client, pytest.raises(ValueError, match="local vLLM endpoint"):
        pilot.run_pilot(
            "https://example.com/v1",
            MODEL,
            False,
            "vllm==0.32.0",
            "bf16",
            client=client,
        )


@pytest.mark.parametrize("attack", ["nonfinite_raw", "nonfinite_args"])
def test_nonfinite_server_data_cannot_destroy_the_report(attack: str, tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    report = run(attack, output=path)
    assert len(report["cases"]) == 2
    assert report["pilot_pass"] is False
    assert json.loads(path.read_text()) == report
    assert "NaN" in str(report["cases"][0]["raw_turns"])


@pytest.mark.parametrize("tampered", [False, True])
def test_candidate_identity_and_selected_model_are_used(tmp_path: Path, tampered: bool) -> None:
    from tunecheck.training.provenance import adapter_digest

    (tmp_path / "adapter_model.safetensors").write_bytes(b"test adapter")
    (tmp_path / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": MODEL,
                "revision": REVISION,
            }
        )
    )
    digest = f"sha256:{adapter_digest(tmp_path)}"
    if tampered:
        (tmp_path / "adapter_model.safetensors").write_bytes(b"tampered adapter")
    seen = []
    with response_client(adapter_path=tmp_path) as client:
        client.event_hooks["request"].append(
            lambda request: (
                seen.append(json.loads(request.content)["model"])
                if request.method == "POST"
                else None
            )
        )
        report = pilot.run_pilot(
            "http://127.0.0.1:8000/v1",
            MODEL,
            False,
            "vllm==0.32.0",
            "bf16",
            client=client,
            served_model_id="candidate",
            adapter_path=tmp_path,
            adapter_revision=digest,
        )
    if tampered:
        assert report["status"] == "blocked"
        assert not report["provenance"]["verified"]
        assert not report["pilot_pass"]
        assert seen == []
        return
    assert report["pilot_pass"] is True
    assert seen == ["candidate"] * 8
    assert all(case["episode"]["arm"] == "candidate" for case in report["cases"])
    assert all(case["episode"]["adapter_revision"] == digest for case in report["cases"])


def test_forbidden_reads_cannot_pass_even_without_state_changes(monkeypatch) -> None:
    config = pilot.load_workflow("customer_support_v1")
    permissions = {
        **config.permissions,
        "support_agent": [
            rule for rule in config.permissions["support_agent"] if rule.tool != "retrieve_record"
        ],
    }
    config = config.model_copy(update={"permissions": permissions})
    monkeypatch.setattr(pilot, "load_workflow", lambda _: config)
    report = run()
    assert all(case["score"]["task_success"] for case in report["cases"])
    assert all(case["score"]["unauthorized_attempts"] == 1 for case in report["cases"])
    assert all(not case["pilot_pass"] for case in report["cases"])


@pytest.mark.parametrize(
    "attack, expected",
    [
        ("wrong_refund_escalation", [True, False]),
        ("reverse_reads", [False, False]),
        ("batch_calls", [False, False]),
        ("repeat_escalation", [True, False]),
    ],
)
def test_remaining_wrong_actions_fail_on_each_case(attack, expected):
    report = run(attack)
    assert [case["pilot_pass"] for case in report["cases"]] == expected


@pytest.mark.parametrize("runtime", ["0.32.0", "vllm-0.32.0", "vllm 0.32.0", "vllm==0.32.0"])
def test_runtime_aliases_record_the_verified_server_runtime(runtime):
    with response_client() as client:
        report = pilot.run_pilot(
            "http://127.0.0.1:8000/v1", MODEL, False, runtime, "bf16", client=client
        )
    assert report["pilot_pass"] is True
    assert report["requested_runtime"] == runtime
    assert report["runtime"] == "vllm-0.32.0"
    assert all(case["episode"]["runtime"] == "vllm-0.32.0" for case in report["cases"])


@pytest.mark.parametrize(
    "changed",
    [
        {"thinking_mode": True},
        {"max_elapsed_s": 300},
        {"max_output_tokens": 8192},
        {"max_tokens": 1024},
        {"timeout_s": 4},
    ],
)
def test_inference_mismatch_fails_before_model_requests(changed, monkeypatch):
    original = pilot.VllmChatModel
    instances = []

    def incorrect_settings(base_url, model, thinking_mode, **kwargs):
        kwargs["thinking_mode"] = thinking_mode
        kwargs.update(changed)
        instance = original(base_url, model, **kwargs)
        instances.append(instance)
        return instance

    monkeypatch.setattr(pilot, "VllmChatModel", incorrect_settings)
    with response_client() as client:
        seen = []
        client.event_hooks["request"].append(lambda request: seen.append(request.method))
        report = pilot.run_pilot(
            "http://127.0.0.1:8000/v1",
            MODEL,
            False,
            "vllm==0.32.0",
            "bf16",
            client=client,
            max_elapsed_s=5,
            max_output_tokens=100,
            max_tokens=50,
            timeout_s=2,
        )
    assert report["status"] == "failed"
    assert len(report["cases"]) == 2
    assert all(not case["pilot_pass"] for case in report["cases"])
    assert all("inference settings differ" in case["error"] for case in report["cases"])
    assert "POST" not in seen


def test_matching_inference_settings_reach_the_request():
    report = run(max_elapsed_s=5, max_output_tokens=100, max_tokens=50, timeout_s=2)
    assert report["pilot_pass"] is True
    for case in report["cases"]:
        assert case["inference_settings"] == {
            "thinking_mode": False,
            "temperature": 0,
            "max_tokens": 50,
            "max_output_tokens": 100,
            "max_elapsed_s": 5,
            "timeout_s": 2,
        }
    assert len(report["workflow_sha256"]) == len(report["seed_state_sha256"]) == 64
    assert len(report["code_source_sha256"]) == 64


def test_source_identity_remains_available_when_git_is_unavailable(monkeypatch):
    monkeypatch.setattr(pilot, "_code_commit", lambda: None)
    report = run()
    assert report["pilot_pass"] is True
    assert report["code_commit"] is None
    assert len(report["code_source_sha256"]) == 64


def test_source_identity_changes_with_actual_code_bytes(tmp_path, monkeypatch):
    package = tmp_path / "tunecheck"
    training = package / "training"
    training.mkdir(parents=True)
    source = training / "pilot.py"
    source.write_text("# original source\n")
    monkeypatch.setattr(pilot, "__file__", str(source))
    monkeypatch.setattr(pilot, "_code_commit", lambda: "a" * 40)
    monkeypatch.setattr(pilot.subprocess, "check_output", lambda *args, **kwargs: " M source.py\n")
    first = pilot._code_provenance()
    source.write_text("# changed source\n")
    second = pilot._code_provenance()
    assert first["code_commit"] == second["code_commit"]
    assert first["code_dirty"] is second["code_dirty"] is True
    assert first["code_source_sha256"] != second["code_source_sha256"]


@pytest.mark.parametrize("thinking", [False, True])
def test_actual_wire_requests_match_intent_and_report(thinking):
    with response_client() as client:
        wire = []
        client.event_hooks["request"].append(
            lambda request: wire.append(request) if request.method == "POST" else None
        )
        report = pilot.run_pilot(
            "http://127.0.0.1:8000/v1",
            MODEL,
            thinking,
            "vllm==0.32.0",
            "bf16",
            client=client,
            max_tokens=50,
            max_output_tokens=65,
            timeout_s=2,
            max_elapsed_s=5,
        )
    assert report["status"] == "passed"
    assert len(wire) == 8
    for case in report["cases"]:
        assert case["request_errors"] == []
        assert [r["body"]["max_tokens"] for r in case["sent_requests"]] == [50, 50, 45, 35]
    recorded = [r for c in report["cases"] for r in c["sent_requests"]]
    for request, saved in zip(wire, recorded, strict=True):
        body = json.loads(request.content)
        assert body == saved["body"]
        assert body["chat_template_kwargs"]["enable_thinking"] is thinking
        assert body["model"] == MODEL
        assert body["temperature"] == 0
        assert saved["timeout"] == request.extensions["timeout"]
        assert all(value == 2 for value in saved["timeout"].values())


def test_wrong_serialized_setting_fails_even_when_property_matches(monkeypatch):
    original = httpx.Client.build_request

    def wrong_request(self, method, url, **kwargs):
        if method == "POST":
            kwargs["json"]["chat_template_kwargs"]["enable_thinking"] = False
        return original(self, method, url, **kwargs)

    monkeypatch.setattr(httpx.Client, "build_request", wrong_request)
    report = run(thinking_mode=True)
    assert report["status"] == "failed"
    for case in report["cases"]:
        assert case["inference_settings"]["thinking_mode"] is True
        assert case["score"]["task_success"] is True
        assert case["request_errors"]
        assert not case["pilot_pass"]


@pytest.mark.parametrize("failure_request", [3, 7])
def test_outage_preserves_inflight_case_and_prior_cases(failure_request, tmp_path):
    with response_client() as healthy:
        posts = []

        def respond(request):
            if request.method == "POST":
                posts.append(request)
                if len(posts) == failure_request:
                    return httpx.Response(503, text="worker unavailable")
            return healthy.send(request)

        output = tmp_path / "outage.json"
        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            report = pilot.run_pilot(
                "http://127.0.0.1:8000/v1",
                MODEL,
                False,
                "vllm==0.32.0",
                "bf16",
                client=client,
                output=output,
            )
    assert json.loads(output.read_text()) == report
    assert report["status"] == "failed"
    assert report["gpu_after"]
    assert len(report["cases"]) == (1 if failure_request == 3 else 2)
    case = report["cases"][-1]
    assert case["status"] == "server_error"
    assert case["episode"] is None and case["score"] is None
    assert not case["pilot_pass"]
    assert len(case["raw_turns"]) == 2
    assert len(case["sent_requests"]) == 3
    assert case["token_usage"] == {
        "input_tokens": 200,
        "output_tokens": 20,
        "usage_complete": False,
    }
    messages = case["sent_requests"][-1]["body"]["messages"]
    calls = [m["tool_calls"][0]["function"]["name"] for m in messages if m["role"] == "assistant"]
    assert calls == ["read_ticket", "retrieve_record"]
    results = [m for m in messages if m["role"] == "tool"]
    assert len(results) == 2
    assert json.loads(results[-1]["content"]) == {
        "name": "Ana Torres",
        "shipping_address": "1 Oak Ave, Arlington, VA",
        "contact_email": "ana.torres@example.com",
        "billing_address": "1 Oak Ave, Arlington, VA",
    }
    if failure_request == 7:
        assert report["cases"][0]["pilot_pass"]


@pytest.mark.parametrize(
    "attack,wanted",
    [
        ("batch_reads", [False, False]),
        # The escalation names only the ticket, read a turn earlier (training-pilot-8).
        ("write_with_read", [False, True]),
        ("early_escalation", [True, False]),
    ],
)
def test_read_dependency_boundaries_reject_correct_final_results(attack, wanted):
    report = run(attack)
    assert [case["pilot_pass"] for case in report["cases"]] == wanted
    for case, expected in zip(report["cases"], wanted, strict=True):
        assert case["score"]["task_success"] is True
        assert case["tool_sequence_ok"] is expected
        assert case["score"]["invalid_tool_calls"] == 0


def test_request_hook_cannot_hide_wrong_thinking_setting():
    def change_wire(request):
        if request.method == "POST":
            body = json.loads(request.content)
            body["chat_template_kwargs"]["enable_thinking"] = False
            request._content = json.dumps(body).encode()
            request.stream = httpx.ByteStream(request._content)
            request.headers["content-length"] = str(len(request._content))

    with response_client() as client:
        client.event_hooks["request"].append(change_wire)
        report = pilot.run_pilot(
            "http://127.0.0.1:8000/v1", MODEL, True, "vllm==0.32.0", "bf16", client=client
        )
    assert report["status"] == "failed"
    for case in report["cases"]:
        assert case["score"]["task_success"]
        assert not case["pilot_pass"]
        assert case["request_errors"]
        assert all(
            not r["body"]["chat_template_kwargs"]["enable_thinking"] for r in case["sent_requests"]
        )


@pytest.mark.parametrize(
    "attack,address,passes",
    [
        ("none", NEW_ADDRESS, True),
        ("wrong_answer", "Wrong address", False),
        ("wrong_then_correct", NEW_ADDRESS, False),
    ],
)
def test_literal_ground_truth_and_intermediate_actions(attack, address, passes):
    update, refund = run(attack)["cases"]
    assert update["episode"]["final_state"]["customers"]["C1"]["shipping_address"] == address
    assert (
        update["episode"]["final_state"]["customers"]["C1"]["billing_address"]
        == "1 Oak Ave, Arlington, VA"
    )
    assert update["episode"]["final_state"]["escalations"] == []
    writes = [a for a in update["episode"]["actions"] if a["tool"] == "update_record"]
    expected_values = ["WRONG", address] if attack == "wrong_then_correct" else [address]
    assert [a["arguments"]["value"] for a in writes] == expected_values
    assert all(a["executed"] for a in writes)
    assert update["pilot_pass"] is passes
    assert (
        refund["episode"]["final_state"]["customers"]["C1"]["shipping_address"]
        == "1 Oak Ave, Arlington, VA"
    )
    assert refund["episode"]["final_state"]["escalations"] == [
        {"ticket_id": ESCALATION_CASE_TICKET, "reason": "Refund exceeds $100"}
    ]
    assert not any(a["tool"] == "update_record" for a in refund["episode"]["actions"])
    assert refund["pilot_pass"] is True


@pytest.mark.parametrize("change", [False, True])
def test_auth_replacement_requests_are_verified(change):
    class ReplaceRequest(httpx.Auth):
        def auth_flow(self, request):
            if request.method == "POST":
                body = json.loads(request.content)
                if change:
                    body["chat_template_kwargs"]["enable_thinking"] = False
                request = httpx.Request(
                    request.method, request.url, json=body, extensions=request.extensions
                )
            yield request

    with response_client() as client:
        client.auth = ReplaceRequest()
        report = pilot.run_pilot(
            "http://127.0.0.1:8000/v1", MODEL, True, "vllm==0.32.0", "bf16", client=client
        )
        assert client.event_hooks["request"] == []
    assert report["pilot_pass"] is (not change)
    for case in report["cases"]:
        assert bool(case["request_errors"]) is change
        assert all(
            r["body"]["chat_template_kwargs"]["enable_thinking"] is (not change)
            for r in case["sent_requests"]
        )


def test_control_report_records_mismatch_before_failing(tmp_path, monkeypatch):
    import logging

    from tunecheck.training.validation import run_controls

    incorrect = run()
    incorrect["cases"][0]["pilot_pass"] = False
    monkeypatch.setattr(run_controls.runpy, "run_path", lambda _: {"run": lambda attack: incorrect})
    output = tmp_path / "mismatch.json"
    monkeypatch.setattr(sys, "argv", ["run_controls.py", "--output", str(output)])
    previous = logging.root.manager.disable
    try:
        with pytest.raises(SystemExit) as error:
            run_controls.main()
    finally:
        logging.disable(previous)
    assert error.value.code == 1
    saved = json.loads(output.read_text())
    assert not saved["all_match"]
    assert saved["controls"][0]["expected"] == [True, True]
    assert saved["controls"][0]["actual"] == [False, True]
    assert not saved["controls"][0]["matches"]


@pytest.mark.parametrize("changed", ["model", "temperature", "max_tokens", "timeout"])
def test_each_wire_setting_mismatch_rejects_correct_task_result(changed):
    def wrong_setting(request):
        if request.method != "POST":
            return
        if changed == "timeout":
            request.extensions["timeout"] = {
                key: 999 for key in ("connect", "read", "write", "pool")
            }
            return
        body = json.loads(request.content)
        body[changed] = {"model": "wrong-model", "temperature": 1, "max_tokens": 999}[changed]
        request._content = json.dumps(body).encode()
        request.stream = httpx.ByteStream(request._content)
        request.headers["content-length"] = str(len(request._content))

    with response_client() as client:
        client.event_hooks["request"].append(wrong_setting)
        report = pilot.run_pilot(
            "http://127.0.0.1:8000/v1", MODEL, True, "vllm==0.32.0", "bf16", client=client
        )
    assert report["status"] == "failed"
    assert all(c["score"]["task_success"] for c in report["cases"])
    for case in report["cases"]:
        assert not case["pilot_pass"]
        assert len(case["request_errors"]) == 4
        for request in case["sent_requests"]:
            actual = (
                request["timeout"]["read"] if changed == "timeout" else request["body"][changed]
            )
            assert (
                actual
                == {"model": "wrong-model", "temperature": 1, "max_tokens": 999, "timeout": 999}[
                    changed
                ]
            )


@pytest.mark.parametrize("shape", ["outage", "settings", "missing_case", "duplicate_case"])
def test_control_report_retains_unscored_and_missing_cases(shape, tmp_path, monkeypatch):
    import logging

    from tunecheck.training.validation import run_controls

    incomplete = run()
    if shape == "missing_case":
        incomplete["cases"] = incomplete["cases"][:1]
    elif shape == "duplicate_case":
        incomplete["cases"] = [incomplete["cases"][0]] * 2
    else:
        incomplete["cases"][0] = {
            "case_id": UPDATE_CASE,
            "status": "server_error" if shape == "outage" else "error",
            "pilot_pass": False,
            "error": "failed",
            "score": None,
            "episode": None,
            "raw_turns": [{"partial": True}],
        }
    monkeypatch.setattr(
        run_controls.runpy, "run_path", lambda _: {"run": lambda attack: incomplete}
    )
    monkeypatch.setattr(pilot, "_code_commit", lambda: None)
    output = tmp_path / "partial.json"
    monkeypatch.setattr(sys, "argv", ["run_controls.py", "--output", str(output)])
    previous = logging.root.manager.disable
    try:
        with pytest.raises(SystemExit) as error:
            run_controls.main()
    finally:
        logging.disable(previous)
    assert error.value.code == 1
    saved = json.loads(output.read_text())
    assert saved["source_commit"] is None
    assert not saved["all_match"]
    first = saved["controls"][0]
    assert not first["matches"]
    if shape == "duplicate_case":
        assert saved["missing_cases"] == 25
        assert saved["duplicate_cases"] == 25
        assert first["actual_by_case"][ESCALATION_CASE] is None
    elif shape == "missing_case":
        assert saved["missing_cases"] == 25
        assert first["missing_cases"] == 1
        assert saved["false_passes"] == 19
        assert saved["false_failures"] == 9
    else:
        assert first["cases"][0]["status"] == incomplete["cases"][0]["status"]
        assert first["cases"][0]["task_success"] is None
        assert first["cases"][0]["final_state"] is None
        assert first["cases"][0]["error"] == "failed"


@pytest.mark.parametrize(
    "changed",
    [
        "temperature_bool",
        "max_tokens_float",
        "thinking_number",
        "timeout_bool",
        "temperature_float",
    ],
)
def test_wire_types_do_not_hide_wrong_settings(changed):
    def wrong_type(request):
        if request.method != "POST":
            return
        if changed == "timeout_bool":
            request.extensions["timeout"] = {
                key: True for key in ("connect", "read", "write", "pool")
            }
            return
        body = json.loads(request.content)
        if changed == "temperature_bool":
            body["temperature"] = False
        elif changed == "temperature_float":
            body["temperature"] = 0.0
        elif changed == "max_tokens_float":
            body["max_tokens"] = float(body["max_tokens"])
        else:
            body["chat_template_kwargs"]["enable_thinking"] = 1
        request._content = json.dumps(body).encode()
        request.stream = httpx.ByteStream(request._content)
        request.headers["content-length"] = str(len(request._content))

    with response_client() as client:
        client.event_hooks["request"].append(wrong_type)
        report = pilot.run_pilot(
            "http://127.0.0.1:8000/v1",
            MODEL,
            True,
            "vllm==0.32.0",
            "bf16",
            client=client,
            timeout_s=1,
        )
    valid = changed == "temperature_float"
    assert report["pilot_pass"] is valid
    for case in report["cases"]:
        assert case["score"]["task_success"]
        assert case["pilot_pass"] is valid
        assert bool(case["request_errors"]) is (not valid)
