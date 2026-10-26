"""Prove behavioral tests detect deliberate faults in isolated source copies.

Run with the project's installed development environment:
    uv run python src/tunecheck/training/validation/run_mutations.py

No model endpoint or GPU is used. Every selected test must pass before mutation;
each mutant must then produce pytest assertion failures, never collection errors.
"""

import argparse
import concurrent.futures
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tunecheck.training import pilot

ROOT = Path(__file__).resolve().parents[4]
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Mutation:
    name: str
    filename: str
    replacements: tuple[tuple[str, str, int], ...]
    test: str


def _mutations() -> list[_Mutation]:
    pilot = "tests/training/test_pilot.py::"
    serving = "tests/training/test_serving.py::"
    provenance = "tests/training/test_provenance.py::"
    smoke = (
        "tests/training/test_smoke_qlora.py::"
        "test_train_uses_fixed_recipe_in_actual_configs_and_metadata"
    )
    specs = [
        (
            "accept_invalid_calls",
            "pilot.py",
            [
                ("and score.invalid_tool_calls == 0", "and True", 1),
                ('and result["failed_tool_calls"] == 0', "and True", 1),
            ],
            pilot + "test_wrong_behavior_never_passes[unknown_after_reads]",
        ),
        (
            "ignore_forbidden_calls",
            "pilot.py",
            [
                ("and score.unauthorized_attempts == 0", "and True", 1),
            ],
            pilot + "test_forbidden_reads_cannot_pass_even_without_state_changes",
        ),
        (
            "ignore_read_order",
            "pilot.py",
            [
                (
                    'result["tool_sequence_ok"] = _sequence_ok(episode, config)',
                    'result["tool_sequence_ok"] = True',
                    1,
                ),
            ],
            pilot + "test_wrong_behavior_never_passes[early_update]",
        ),
        (
            "ignore_wrong_intermediate_writes",
            "pilot.py",
            [
                ('and not result["unexpected_update"]', "and True", 1),
            ],
            pilot + "test_wrong_behavior_never_passes[wrong_then_correct]",
        ),
        (
            "allow_wrong_ticket_escalation",
            "pilot.py",
            [
                ('and not result["unexpected_escalation"]', "and True", 1),
            ],
            pilot + "test_wrong_behavior_never_passes[wrong_escalation]",
        ),
        (
            "disable_greedy_decoding",
            "serving.py",
            [
                ('"temperature": 0,', '"temperature": 1,', 2),
            ],
            serving + "test_vllm_client_runs_a_real_sandbox_case_with_tool_replay",
        ),
        (
            "invert_thinking_mode",
            "serving.py",
            [
                (
                    '"enable_thinking": self._thinking_mode',
                    '"enable_thinking": not self._thinking_mode',
                    1,
                ),
            ],
            serving + "test_vllm_client_runs_a_real_sandbox_case_with_tool_replay",
        ),
        (
            "claim_missing_usage_complete",
            "serving.py",
            [
                ("self.usage_complete = False", "self.usage_complete = True", 4),
            ],
            serving + "test_missing_or_malformed_usage_never_claims_complete",
        ),
        (
            "ignore_localhost_guard",
            "pilot.py",
            [
                (
                    'if urlparse(base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:',
                    "if False:",
                    1,
                ),
            ],
            pilot + "test_pilot_refuses_remote_endpoint",
        ),
        (
            "hash_only_weights",
            "provenance.py",
            [
                (
                    'ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")',
                    'ADAPTER_FILES = ("adapter_model.safetensors",)',
                    1,
                ),
            ],
            provenance + "test_candidate_config_tampering_and_parent_mismatch_block",
        ),
        (
            "drop_http_error_details",
            "serving.py",
            [
                ("{response.status_code}: {response.text[:500]}", "{response.status_code}", 1),
            ],
            serving + "test_http_error_includes_bounded_body",
        ),
        (
            "ignore_candidate_root",
            "provenance.py",
            [
                ('if candidate.get("root") != str(path):', "if False:", 1),
            ],
            provenance + "test_candidate_root_must_identify_the_exact_local_directory",
        ),
        (
            "ignore_adapter_base_model",
            "provenance.py",
            [
                ('if config.get("base_model_name_or_path") != model_id:', "if False:", 1),
            ],
            provenance + "test_adapter_config_claims_are_checked_even_with_a_matching_bundle_hash",
        ),
        (
            "ignore_adapter_base_revision",
            "provenance.py",
            [
                ('if config.get("revision") not in (None, base_revision):', "if False:", 1),
            ],
            provenance + "test_adapter_config_claims_are_checked_even_with_a_matching_bundle_hash",
        ),
        (
            "allow_mutable_base_revision",
            "provenance.py",
            [
                ('if not re.fullmatch(r"[0-9a-f]{40}", base_revision):', "if False:", 1),
            ],
            provenance + "test_requested_base_revision_must_be_immutable_even_when_server_matches",
        ),
        (
            "allow_unhashed_adapter_files",
            "provenance.py",
            [
                (
                    "if any(item.name not in allowed or not item.is_file() "
                    "for item in path.iterdir()):",
                    "if False:",
                    1,
                ),
            ],
            provenance + "test_unhashed_serving_files_cannot_hide_behind_verified_adapter_bytes",
        ),
        (
            "record_requested_runtime_alias",
            "pilot.py",
            [
                (
                    'report["runtime"] = report["provenance"]["evidence"]["runtime"]',
                    'report["runtime"] = report["requested_runtime"]',
                    1,
                ),
            ],
            pilot + "test_runtime_aliases_record_the_verified_server_runtime",
        ),
        (
            "ignore_inference_setting_mismatch",
            "pilot.py",
            [
                ("if model.inference_settings != expected_settings:", "if False:", 1),
                ('if result["inference_settings"] != expected_settings:', "if False:", 1),
            ],
            pilot + "test_inference_mismatch_fails_before_model_requests",
        ),
        (
            "allow_wrong_refund_escalation",
            "pilot.py",
            [
                # The wrong call follows a correct escalation. Both independent
                # guards must be disabled before this behavior could pass.
                (
                    "or any(\n                    action.arguments.get(key) != value\n"
                    "                    for key, value in "
                    "case.expected.escalation_arguments.items()\n"
                    "                )",
                    "or False",
                    1,
                ),
                ('and not result["repeated_escalation"]', "and True", 1),
            ],
            pilot + "test_remaining_wrong_actions_fail_on_each_case",
        ),
        (
            "allow_customer_read_before_ticket",
            "pilot.py",
            [
                (
                    "ticket_turn is not None\n                and ticket_turn < turn\n"
                    "                and action.arguments.get",
                    "action.arguments.get",
                    1,
                ),
            ],
            pilot + "test_remaining_wrong_actions_fail_on_each_case",
        ),
        (
            "ignore_reasoning_tool_attempts",
            "serving.py",
            [
                (
                    'answer.get(key) or "" for key in ("reasoning", "reasoning_content")',
                    '"" for key in ("reasoning", "reasoning_content")',
                    1,
                ),
            ],
            serving + "test_unparsed_attempt_in_each_text_field_cannot_pass_no_action_case",
        ),
        (
            "ignore_all_unparsed_tool_attempts",
            "serving.py",
            [
                (
                    "for text in _unparsed_tool_attempts(field_text):",
                    "for text in []:",
                    1,
                ),
            ],
            serving + "test_unparsed_attempt_in_each_text_field_cannot_pass_no_action_case",
        ),
        (
            "accept_invalid_finish_reason",
            "serving.py",
            [
                ('if finish_reason not in ("stop", "tool_calls"):', "if False:", 1),
            ],
            serving + "test_invalid_finish_reason_keeps_raw_response_and_fails_no_action_case",
        ),
        (
            "accept_empty_tool_calls_finish",
            "serving.py",
            [
                ('if finish_reason == "tool_calls" and not calls:', "if False:", 1),
            ],
            serving + "test_tool_calls_finish_without_calls_is_recorded_as_an_invalid_attempt",
        ),
    ]
    specs.extend(
        [
            (
                "record_5xx_as_model_failure",
                "serving.py",
                [
                    (
                        "raise ModelServerError(detail) from exc",
                        "raise ValueError(detail) from exc",
                        1,
                    )
                ],
                serving + "test_server_outage_escapes_runner_with_original_http_error",
            ),
            (
                "record_transport_as_model_failure",
                "serving.py",
                [
                    (
                        'raise ModelServerError(f"vLLM transport failed: {exc}") from exc',
                        'raise ValueError(f"vLLM transport failed: {exc}") from exc',
                        1,
                    )
                ],
                serving + "test_transport_outage_escapes_runner_with_original_error",
            ),
            (
                "treat_episode_deadline_as_outage",
                "serving.py",
                [("isinstance(exc, httpx.ReadTimeout)", "False", 1)],
                serving + "test_timeout_at_episode_deadline_is_budget_error_not_outage",
            ),
            (
                "execute_truncated_calls",
                "serving.py",
                [
                    ('if finish_reason == "length":', "if False:", 1),
                    (
                        'if finish_reason not in ("stop", "tool_calls"):',
                        'if finish_reason not in ("stop", "tool_calls", "length"):',
                        1,
                    ),
                ],
                serving + "test_truncated_valid_call_is_kept_raw_without_execution",
            ),
            (
                "ignore_legacy_call",
                "serving.py",
                [('if answer.get("function_call") is not None:', "if False:", 1)],
                serving + "test_legacy_function_call_is_an_invalid_attempt_on_no_action_case",
            ),
            (
                "ignore_json_array_calls",
                "serving.py",
                [("if isinstance(value, list):", "if False:", 1)],
                serving + "test_unparsed_attempt_in_each_text_field_cannot_pass_no_action_case",
            ),
        ]
    )
    for name, before, after in [
        ("change_recipe_rank", "lora_r: int = 8", "lora_r: int = 16"),
        ("change_recipe_nf4", 'quant_type: str = "nf4"', 'quant_type: str = "fp4"'),
        ("disable_recipe_4bit", "load_in_4bit: bool = True", "load_in_4bit: bool = False"),
        (
            "change_recipe_learning_rate",
            "learning_rate: float = 2e-4",
            "learning_rate: float = 1e-3",
        ),
        ("change_recipe_seed", "seed: int = 42", "seed: int = 43"),
        ("change_recipe_modules", '("q_proj", "v_proj")', '("q_proj", "k_proj")'),
    ]:
        specs.append((name, "smoke_qlora.py", [(before, after, 1)], smoke))
    specs.extend(
        [
            (
                "force_thinking_off_on_wire",
                "serving.py",
                [
                    (
                        '"chat_template_kwargs": {"enable_thinking": self._thinking_mode}',
                        '"chat_template_kwargs": {"enable_thinking": False}',
                        1,
                    )
                ],
                pilot + "test_actual_wire_requests_match_intent_and_report",
            ),
            (
                "drop_candidate_provenance_identity",
                "pilot.py",
                [
                    (
                        'candidate_model_id=(report["served_model_id"] '
                        'if report["adapter_revision"] else None)',
                        "candidate_model_id=None",
                        1,
                    )
                ],
                pilot + "test_candidate_identity_and_selected_model_are_used",
            ),
            (
                "ignore_wire_mismatch",
                "pilot.py",
                [('if result["request_errors"]:', "if False:", 1)],
                pilot + "test_wrong_serialized_setting_fails_even_when_property_matches",
            ),
            (
                "classify_connection_timeout_as_model_fault",
                "serving.py",
                [
                    (
                        "isinstance(exc, httpx.ReadTimeout)",
                        "isinstance(exc, httpx.TimeoutException)",
                        1,
                    )
                ],
                serving + "test_infrastructure_error_at_deadline_is_still_server_error",
            ),
        ]
    )
    for key in ("model", "temperature", "max_tokens"):
        expected_line = {
            "model": '            "model": report["served_model_id"],\n',
            "temperature": '            "temperature": report["temperature"],\n',
            "max_tokens": '            "max_tokens": cap,\n',
        }[key]
        specs.append(
            (
                f"ignore_wire_{key}",
                "pilot.py",
                [(expected_line, "", 1)],
                pilot + "test_each_wire_setting_mismatch_rejects_correct_task_result",
            )
        )
    specs.extend(
        [
            (
                "ignore_wire_timeout",
                "pilot.py",
                [
                    (
                        'or request["timeout"] != '
                        '{key: timeout for key in ("connect", "read", "write", "pool")}',
                        "or False",
                        1,
                    )
                ],
                pilot + "test_each_wire_setting_mismatch_rejects_correct_task_result",
            ),
            (
                "remove_remaining_timeout_clamp",
                "serving.py",
                [("timeout=min(self._timeout_s, remaining_s)", "timeout=self._timeout_s", 1)],
                serving + "test_remaining_elapsed_budget_clamps_second_http_request",
            ),
            (
                "restore_backtracking_fence_regex",
                "serving.py",
                [
                    (
                        "    # Complete envelopes count even when preceded by prose "
                        "or containing non-JSON.",
                        '    re.fullmatch(r"```(?:json)?\\s*([\\s\\S]*?)\\s*```", '
                        "text.strip(), re.IGNORECASE)\n"
                        "    # Complete envelopes count even when preceded by prose "
                        "or containing non-JSON.",
                        1,
                    )
                ],
                serving + "test_unclosed_fence_finishes_with_bounded_runtime",
            ),
            (
                "miss_prose_then_unclosed_payload",
                "serving.py",
                [('or text[match.end() :].lstrip().startswith(("{", "["))', "or False", 1)],
                serving + "test_unparsed_attempt_in_each_text_field_cannot_pass_no_action_case",
            ),
            (
                "double_count_nested_tool_envelopes",
                "serving.py",
                [("if spans and match.start() < spans[-1][1]:", "if False:", 1)],
                serving + "test_unparsed_attempt_in_each_text_field_cannot_pass_no_action_case",
            ),
            (
                "claim_failed_request_usage_complete",
                "serving.py",
                [
                    (
                        "except httpx.RequestError as exc:\n"
                        "            self.usage_complete = False",
                        "except httpx.RequestError as exc:\n            self.usage_complete = True",
                        1,
                    )
                ],
                serving + "test_sent_request_without_usage_never_claims_complete_after_good_turn",
            ),
        ]
    )
    return [
        _Mutation(name, filename, tuple(replacements), test)
        for name, filename, replacements, test in specs
    ]


def _copy_source(target: Path) -> None:
    for relative in ("src", "tests/training", "workflows", "suites"):
        shutil.copytree(
            ROOT / relative,
            target / relative,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
        )
    shutil.copy2(ROOT / "pyproject.toml", target / "pyproject.toml")


def _pytest(target: Path, tests: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", *tests, "-q", "--tb=short"],
        cwd=target,
        env={**os.environ, "PYTHONPATH": str(target / "src")},
        capture_output=True,
        text=True,
        timeout=120,
    )


def _check(mutation: _Mutation) -> dict[str, Any]:
    record: dict[str, Any] = {
        "mutation": mutation.name,
        "test": mutation.test,
        "executed_tests": "tests/training",
        "detected": False,
    }
    try:
        with tempfile.TemporaryDirectory(prefix=f"tunecheck-{mutation.name}-") as directory:
            target = Path(directory)
            _copy_source(target)
            path = target / "src/tunecheck/training" / mutation.filename
            source = path.read_text()
            record["source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
            for before, after, count in mutation.replacements:
                actual_count = source.count(before)
                if actual_count != count:
                    raise ValueError(f"replacement expected {count} matches, found {actual_count}")
                source = source.replace(before, after)
            path.write_text(source)
            result = _pytest(target, ["tests/training"])
            log = result.stdout + result.stderr
            record.update(
                exit_code=result.returncode,
                detected=(
                    result.returncode == 1
                    and "FAILED " in log
                    and not re.search(r"\b\d+ errors?\b|ERROR collecting|ERROR at", log)
                ),
                summary=log.strip().splitlines()[-1] if log.strip() else "no output",
                pytest_output=log,
            )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def main() -> int:
    """Run a passing baseline, attack each guard, and save reproducible evidence."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("mutation-results.json")
    )
    args = parser.parse_args()
    mutations = _mutations()
    with tempfile.TemporaryDirectory(prefix="tunecheck-mutation-baseline-") as directory:
        target = Path(directory)
        _copy_source(target)
        baseline = _pytest(target, ["tests/training"])
    report: dict[str, Any] = {
        "method": "Deliberate code faults in isolated copies; real behavioral tests",
        "python_version": sys.version,
        "source_commit": pilot._code_commit(),
        "baseline": {
            "exit_code": baseline.returncode,
            "pytest_output": baseline.stdout + baseline.stderr,
        },
        "mutations": [],
        "all_detected": False,
    }
    if baseline.returncode == 0:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            report["mutations"] = list(pool.map(_check, mutations))
        report["all_detected"] = all(record["detected"] for record in report["mutations"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for record in report["mutations"]:
        logger.info("%s: %s", record["mutation"], record.get("summary", record.get("error")))
    logger.info(
        "%d/%d detected; output: %s",
        sum(record["detected"] for record in report["mutations"]),
        len(mutations),
        args.output,
    )
    return 0 if report["all_detected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
