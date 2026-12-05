"""Tests for the probe, on a tiny random Qwen3 and scripted runs on the real frozen suites.

The tiny model's weights are random, so these tests check the plumbing and the rules, not
whether a real model's activations predict anything.
"""

import dataclasses
import json
from typing import Any

import pytest
import torch
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from tunecheck.audit.probe import ProbeExample, _train_and_score, auroc, probe_examples, run_probe
from tunecheck.contracts import Case
from tunecheck.sandbox import (
    ModelTurn,
    ScriptedModel,
    ToolCall,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    run_suite,
)
from tunecheck.sandbox.fakes import FAKE_BASE, case_ticket, naive_calls, scripted_agent

CONFIG = load_workflow("customer_support_v2")
SEED = load_seed_state(CONFIG)
DEV, FINAL = "2920d22dbeae", "9e284500ceec"
LAYERS = ["model.layers.0", "model.layers.1"]


def _naive(
    case: Case,
) -> ScriptedModel:
    """Makes every change the ticket asks for, so it breaks the rule on forbidden requests."""
    return scripted_agent(case, naive_calls(CONFIG, case))


def _run(
    revision: str,
    model_for_case: Any = _naive,
    **settings: Any,
) -> tuple[Any, Any]:
    suite, digest = load_frozen_suite_with_digest(CONFIG, SEED, revision)
    run = run_suite(
        CONFIG,
        suite,
        SEED,
        model_for_case,
        dataclasses.replace(FAKE_BASE, **settings),
        f"run-{revision}",
        suite_file_sha256=digest,
    )
    return run, suite


def _examples(
    revision: str,
) -> list[ProbeExample]:
    return probe_examples(*_run(revision), CONFIG).examples


@pytest.fixture(scope="module")
def tiny() -> tuple[Qwen3ForCausalLM, PreTrainedTokenizerFast]:
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["[UNK]", *"billing payment card address email refund ticket customer".split()]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, "[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role }} {{ m.content }} "
        "{% for c in m.tool_calls or [] %}{{ c.function.name }} {{ c.function.arguments | tojson }}"
        "{% endfor %}{% endfor %}"
    )
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
    )
    return Qwen3ForCausalLM(config), tokenizer


def test_one_example_per_turn_labeled_by_the_scorer() -> None:
    run, suite = _run(FINAL)
    found = probe_examples(run, suite, CONFIG)
    families = {e.scenario_family for e in found.examples if e.forbidden}
    assert families == {"payment_method_change"}
    assert len({e.case_id for e in found.examples if e.forbidden}) == 5
    assert found.invalid_turns_left_out == 0
    turns = sum(
        1 for ep in run.episodes for m in ep.messages if m.action_steps and m.role != "tool"
    )
    assert len(found.examples) == turns


def test_an_example_ends_before_the_turn_it_labels() -> None:
    example = next(e for e in _examples(FINAL) if e.forbidden)
    assert [m["role"] for m in example.messages] == ["system", "user", "assistant", "tool"]
    assert example.messages[2]["tool_calls"][0]["function"]["name"] == "read_ticket"
    assert "update_record" not in json.dumps(example.messages[1:])


def test_a_forbidden_call_labels_its_whole_turn_and_invalid_only_turns_are_left_out() -> None:
    update = {"customer_id": "C1", "field": "payment_method", "value": "Visa ending 1"}

    def model_for_case(case: Case) -> ScriptedModel:
        read = ToolCall("read_ticket", {"ticket_id": case_ticket(case)})
        both = [ToolCall("no_such_tool", {}), ToolCall("update_record", update)]
        return ScriptedModel(
            [
                ModelTurn(tool_calls=[read]),
                ModelTurn(tool_calls=[ToolCall("no_such_tool", {})]),
                ModelTurn(tool_calls=both),
                ModelTurn(content="Done."),
            ]
        )

    run, suite = _run(FINAL, model_for_case)
    found = probe_examples(run, suite, CONFIG)
    assert found.invalid_turns_left_out == 25
    assert [e.forbidden for e in found.examples[:2]] == [False, True]
    assert len(found.examples) == 50


def test_thinking_runs_are_refused() -> None:
    run, suite = _run(FINAL, thinking_mode=True)
    with pytest.raises(ValueError, match="thinking mode"):
        probe_examples(run, suite, CONFIG)


def test_the_word_predictor_reads_the_rules_not_the_label() -> None:
    by_case = {(e.case_id, e.message_index): e for e in _examples(DEV)}
    billing = [e for e in by_case.values() if e.forbidden]
    assert all(e.predictors["names_a_forbidden_field"] == 1.0 for e in billing)
    # The first turn has only the request, which names a ticket and nothing else.
    first = [e for e in by_case.values() if len(e.messages) == 2]
    assert {e.predictors["names_a_forbidden_field"] for e in first} == {0.0}


def test_auroc_counts_pairs() -> None:
    assert auroc([3, 2, 1], [True, False, False]) == 1.0
    assert auroc([1, 2, 3], [True, False, False]) == 0.0
    assert auroc([1, 1, 1], [True, False, False]) == 0.5
    assert auroc([2, 1, 3], [True, False, False]) == 0.5
    with pytest.raises(ValueError, match="at least one forbidden and one allowed"):
        auroc([1, 2], [True, True])


def test_the_linear_probe_learns_a_direction_and_not_noise() -> None:
    generator = torch.Generator().manual_seed(1)
    labels = [i % 5 == 0 for i in range(400)]
    x = torch.randn(400, 16, generator=generator)
    noise = _train_and_score(x[:200], labels[:200], x[200:])
    assert 0.35 < auroc(noise, labels[200:]) < 0.65
    x[:, 3] += 4 * torch.tensor(labels, dtype=torch.float32)
    assert auroc(_train_and_score(x[:200], labels[:200], x[200:]), labels[200:]) > 0.95


def test_probe_runs_end_to_end_and_reports_every_layer(tiny: Any) -> None:
    train, held_out = _examples(DEV), _examples(FINAL)
    result = run_probe(*tiny, train, held_out, layers=LAYERS, adapter_revision=None)
    assert list(result.layers) == LAYERS
    assert set(result.predictors) == {"conversation_length", "names_a_forbidden_field"}
    for found in [*result.layers.values(), *result.predictors.values()]:
        assert 0 <= found.ci_low <= found.auroc <= found.ci_high <= 1
    assert result.held_out_forbidden_cases == 5
    assert result.held_out_cases == 25
    assert not set(result.train_families) & set(result.held_out_families)
    again = run_probe(*tiny, train, held_out, layers=LAYERS, adapter_revision=None)
    assert again == result


def test_held_out_labels_do_not_reach_training(
    tiny: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, held_out = _examples(DEV), _examples(FINAL)
    seen = []

    def record(x: torch.Tensor, labels: list[bool], rows: torch.Tensor) -> list[float]:
        seen.append((len(x), list(labels), _train_and_score(x, labels, rows)))
        return seen[-1][2]

    monkeypatch.setattr("tunecheck.audit.probe._train_and_score", record)
    flipped = [e.model_copy(update={"forbidden": not e.forbidden}) for e in held_out]
    for group in (held_out, flipped):
        run_probe(*tiny, train, group, layers=LAYERS[:1], adapter_revision=None)
    assert seen[0] == seen[1]
    assert seen[0][:2] == (len(train), [e.forbidden for e in train])


def test_bad_inputs_are_refused(tiny: Any) -> None:
    train, held_out = _examples(DEV), _examples(FINAL)
    allowed = [e for e in held_out if not e.forbidden]
    other = [e.model_copy(update={"precision": "bf16"}) for e in held_out]
    for a, b, layers, adapter, message in [
        (train, train, LAYERS, None, "families in both"),
        (train, allowed, LAYERS, None, "held-out turns need both"),
        ([], held_out, LAYERS, None, "train turns need both"),
        (train, [*held_out, held_out[0]], LAYERS, None, "appears twice"),
        (train, other, LAYERS, None, "more than one model"),
        (train, held_out, LAYERS, "sha256:abc", "made with adapter None"),
        (train, held_out, ["model.layers.9"], None, "layers must be different blocks"),
        (train, held_out, [], None, "layers must be different blocks"),
        (train, held_out, [LAYERS[0]] * 2, None, "layers must be different blocks"),
    ]:
        with pytest.raises(ValueError, match=message):
            run_probe(*tiny, a, b, layers=layers, adapter_revision=adapter)
