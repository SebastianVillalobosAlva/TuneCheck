"""RunSettings.base_revision: which base weights the server loaded (decision record 0007, B).

Two named forms, `hub:<40 hex>` and `ollama:<64 hex>`, and one placeholder for the
scripted fakes. Each rule is tested on both sides: a good value is accepted and a bad
one is refused. Everything goes through the public functions.
"""

import dataclasses
from typing import Any

import pytest

from tunecheck.sandbox import FAKE_BASE_REVISION, RunSettings, check_parity, run_suite
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, scripted_agent

HUB = "hub:" + "0123456789abcdef" * 2 + "01234567"  # 40 hex characters
OLLAMA = "ollama:" + "0123456789abcdef" * 4  # 64 hex characters
COMMON = {
    "arm": "base",
    "base_model": "Qwen/Qwen3-8B",
    "runtime": "vllm",
    "precision": "bf16",
    "thinking_mode": False,
}


def _settings(base_revision: Any) -> RunSettings:
    return RunSettings(**COMMON, base_revision=base_revision)


@pytest.mark.parametrize("revision", [HUB, OLLAMA])
def test_both_named_forms_are_accepted(revision: str) -> None:
    assert _settings(revision).base_revision == revision


def test_the_fake_placeholder_is_accepted_on_the_scripted_runtime() -> None:
    settings = RunSettings(**{**COMMON, "runtime": "scripted"}, base_revision=FAKE_BASE_REVISION)
    assert settings.base_revision == FAKE_BASE_REVISION


@pytest.mark.parametrize("runtime", ["vllm", "vllm==0.32.0", "ollama", "Scripted", ""])
def test_the_fake_placeholder_is_refused_on_any_other_runtime(runtime: str) -> None:
    with pytest.raises(ValueError, match="only for the scripted fakes"):
        RunSettings(**{**COMMON, "runtime": runtime}, base_revision=FAKE_BASE_REVISION)


def test_two_real_runtimes_with_the_fake_value_cannot_pass_parity() -> None:
    with pytest.raises(ValueError):
        for arm in ("base", "candidate"):
            RunSettings(
                **{**COMMON, "runtime": "vllm==0.32.0", "arm": arm},
                base_revision=FAKE_BASE_REVISION,
                adapter_revision=None if arm == "base" else "a",
            )


def test_the_fake_placeholder_matches_neither_named_form() -> None:
    assert FAKE_BASE_REVISION == "fake:scripted"
    assert not FAKE_BASE_REVISION.startswith(("hub:", "ollama:"))
    assert FAKE_BASE.base_revision == FAKE_BASE_REVISION


@pytest.mark.parametrize(
    "revision",
    [
        HUB.upper(),  # Uppercase prefix and hex.
        "hub:" + "0123456789ABCDEF" * 2 + "01234567",  # Uppercase hex only.
        HUB[:-1],  # Short hex.
        HUB + "0",  # Long hex.
        HUB.removeprefix("hub:"),  # Missing prefix.
        "hub:" + "0123456789abcdef" * 4,  # hub: with 64 hex characters.
        "ollama:" + "0123456789abcdef" * 2 + "01234567",  # ollama: with 40 hex characters.
        OLLAMA.removeprefix("ollama:"),
        HUB + "\n",  # A trailing newline is not a match.
        "hub:" + "g" * 40,
        "fake:scripted ",  # Only the exact constant.
        "fake:other",
        "scripted",
        "",
    ],
)
def test_any_other_value_is_refused(revision: str) -> None:
    with pytest.raises(ValueError, match="base_revision"):
        _settings(revision)


@pytest.mark.parametrize("revision", [None, 40, b"hub:", ["hub:"]])
def test_a_value_that_is_not_text_is_refused(revision: Any) -> None:
    with pytest.raises(ValueError, match="base_revision"):
        _settings(revision)


def test_base_revision_is_required_with_no_default() -> None:
    with pytest.raises(TypeError, match="base_revision"):
        RunSettings(**COMMON)  # type: ignore[call-arg]


def test_a_candidate_on_other_base_weights_is_refused_and_the_same_weights_pass() -> None:
    base = _settings(HUB)
    same = dataclasses.replace(base, arm="candidate", adapter_revision="adapter-1")
    check_parity(base, same)

    other_hub = dataclasses.replace(same, base_revision="hub:" + "f" * 40)
    with pytest.raises(ValueError, match="base_revision"):
        check_parity(base, other_hub)
    other_kind = dataclasses.replace(same, base_revision=OLLAMA)
    with pytest.raises(ValueError, match="base_revision"):
        check_parity(base, other_kind)


def test_a_run_records_base_revision_in_its_settings(config: Any, seed: Any) -> None:
    from tunecheck.sandbox import load_draft_suite

    suite = load_draft_suite(config.workflow)
    run = run_suite(
        config,
        suite,
        seed,
        lambda case: scripted_agent(case, ideal_calls(seed, case)),
        FAKE_BASE,
        "r",
    )
    assert run.settings.base_revision == FAKE_BASE_REVISION
