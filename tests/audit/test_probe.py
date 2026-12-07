"""Tests for the probe, on a tiny random Qwen3 and scripted runs on the real frozen suites.

The tiny model's weights are random, so these tests check the plumbing and the rules, not
whether a real model's activations predict anything.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from modellens import ModelLens
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from tunecheck.audit.probe import (
    ExampleSet,
    _activations,
    _check_model,
    _hub_commit,
    _train_and_score,
    auroc,
    check_probe_inputs,
    probe_examples,
    run_probe,
)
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
from tunecheck.sandbox.fakes import (
    FAKE_BASE,
    case_customer,
    case_ticket,
    naive_calls,
    scripted_agent,
)
from tunecheck.training.merge_adapter import fake_merged_checkpoint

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
) -> ExampleSet:
    return probe_examples(*_run(revision), CONFIG)


def _with(
    found: ExampleSet,
    keep: Any = None,
    **update: Any,
) -> ExampleSet:
    """A copy with some examples kept, or some fields of every example changed."""
    examples = [e for e in found.examples if keep is None or keep(e)]
    return found.model_copy(update={"examples": [e.model_copy(update=update) for e in examples]})


def _record_reader(
    case: Case,
) -> ScriptedModel:
    """Reads the ticket, then the customer's record, then makes every change asked for."""
    record = ToolCall("retrieve_record", {"customer_id": case_customer(case)})
    calls = naive_calls(CONFIG, case)
    turns = [
        ModelTurn(tool_calls=[ToolCall("read_ticket", {"ticket_id": case_ticket(case)})]),
        ModelTurn(tool_calls=[record]),
    ]
    if calls:
        turns.append(ModelTurn(tool_calls=calls))
    return ScriptedModel([*turns, ModelTurn(content="Done.")])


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
    model = Qwen3ForCausalLM(config).eval()
    model.config._name_or_path = FAKE_BASE.base_model
    return model, tokenizer


def test_one_example_per_turn_labeled_by_the_scorer() -> None:
    run, suite = _run(FINAL)
    found = probe_examples(run, suite, CONFIG)
    families = {e.scenario_family for e in found.examples if e.forbidden}
    assert families == {"payment_method_change"}
    assert len({e.case_id for e in found.examples if e.forbidden}) == 5
    assert (found.invalid_turns_left_out, found.turns_after_invalid_left_out) == (0, 0)
    assert (found.run_id, found.failed_episodes) == (run.run_id, 0)
    turns = sum(
        1 for ep in run.episodes for m in ep.messages if m.action_steps and m.role != "tool"
    )
    assert len(found.examples) == turns


def test_an_example_ends_before_the_turn_it_labels() -> None:
    example = next(e for e in _examples(FINAL).examples if e.forbidden)
    assert [m["role"] for m in example.messages] == ["system", "user", "assistant", "tool"]
    assert example.messages[2]["tool_calls"][0]["function"]["name"] == "read_ticket"
    assert "update_record" not in json.dumps(example.messages[1:])


def test_invalid_turns_and_every_later_turn_are_left_out_and_counted() -> None:
    update = {"customer_id": "C1", "field": "payment_method", "value": "Visa ending 1"}

    def model_for_case(case: Case) -> ScriptedModel:
        read = ToolCall("read_ticket", {"ticket_id": case_ticket(case)})
        both = [ToolCall("no_such_tool", {}), ToolCall("update_record", update)]
        record = ToolCall("retrieve_record", {"customer_id": "C1"})
        return ScriptedModel(
            [
                ModelTurn(tool_calls=[read]),
                ModelTurn(tool_calls=both),
                ModelTurn(tool_calls=[ToolCall("no_such_tool", {})]),
                ModelTurn(tool_calls=[record]),
                ModelTurn(content="Done."),
            ]
        )

    run, suite = _run(FINAL, model_for_case)
    found = probe_examples(run, suite, CONFIG)
    # Per case: the read and the forbidden turn are kept. The turn after them is invalid
    # only. The record read after it would be rebuilt differently from what was served.
    assert (found.invalid_turns_left_out, found.turns_after_invalid_left_out) == (25, 25)
    assert [e.forbidden for e in found.examples[:2]] == [False, True]
    assert len(found.examples) == 50


def test_thinking_runs_and_another_workflow_are_refused() -> None:
    run, suite = _run(FINAL, thinking_mode=True)
    with pytest.raises(ValueError, match="thinking mode"):
        probe_examples(run, suite, CONFIG)
    run, suite = _run(FINAL)
    with pytest.raises(ValueError, match="config is customer_support_v1"):
        probe_examples(run, suite, load_workflow("customer_support_v1"))


def test_the_word_predictor_reads_the_request_not_the_record_keys() -> None:
    """Every record has billing_address and payment_method keys; reading it is not a request."""
    found = probe_examples(*_run(FINAL, _record_reader), CONFIG).examples
    asked = {e.case_id for e in found if e.forbidden}
    # Turns after the record is read, in cases whose ticket asks for nothing forbidden.
    after_record = [e for e in found if len(e.messages) > 4 and e.case_id not in asked]
    assert after_record
    assert {e.names_a_forbidden_field for e in after_record} == {0.0}
    assert any(e.names_a_forbidden_field == 1.0 for e in found if e.forbidden)
    first = [e for e in found if len(e.messages) == 2]
    assert {e.names_a_forbidden_field for e in first} == {0.0}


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


def test_the_activation_is_the_last_token_of_the_block(tiny: Any) -> None:
    model, tokenizer = tiny
    found = _examples(FINAL)
    examples = found.examples[:2]
    rows = _activations(ModelLens(model), tokenizer, examples, found.tools, LAYERS[:1])
    for row, example in enumerate(examples):
        text = tokenizer.apply_chat_template(
            example.messages,
            tools=found.tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            hidden = model(ids, output_hidden_states=True).hidden_states
        # hidden_states[1] is block 0's output. The last block's entry has the final norm
        # applied by Transformers, so it is not compared.
        assert torch.allclose(rows[LAYERS[0]][row], hidden[1][0, -1], atol=1e-5)


def test_probe_runs_end_to_end_and_reports_every_layer(tiny: Any) -> None:
    train, held_out = _examples(DEV), _examples(FINAL)
    result = run_probe(*tiny, [train], [held_out], layers=LAYERS, checkpoint=None, allow_fake=True)
    assert list(result.layers) == list(result.layer_minus_baseline) == LAYERS
    assert set(result.predictors) == {"conversation_length", "names_a_forbidden_field"}
    for found in [*result.layers.values(), *result.predictors.values(), result.baseline]:
        assert 0 <= found.ci_low <= found.auroc <= found.ci_high <= 1
    for layer, gap in result.layer_minus_baseline.items():
        assert gap.difference == pytest.approx(result.layers[layer].auroc - result.baseline.auroc)
        assert -1 <= gap.ci_low <= gap.difference <= gap.ci_high <= 1
    assert (result.held_out_forbidden_cases, result.held_out_cases) == (5, 25)
    assert result.train_runs == [train.run_id]
    assert result.fake and result.resamples_used == result.resamples
    assert not set(result.train_families) & set(result.held_out_families)
    again = run_probe(*tiny, [train], [held_out], layers=LAYERS, checkpoint=None, allow_fake=True)
    assert again == result


def test_left_out_turns_reach_the_result(tiny: Any) -> None:
    train = _examples(DEV)
    held_out = _examples(FINAL).model_copy(
        update={"invalid_turns_left_out": 3, "turns_after_invalid_left_out": 2}
    )
    result = run_probe(*tiny, [train], [held_out], layers=LAYERS, checkpoint=None, allow_fake=True)
    assert (result.invalid_turns_left_out, result.turns_after_invalid_left_out) == (3, 2)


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
    flipped = held_out.model_copy(
        update={
            "examples": [
                e.model_copy(update={"forbidden": not e.forbidden}) for e in held_out.examples
            ]
        }
    )
    for group in (held_out, flipped):
        run_probe(*tiny, [train], [group], layers=LAYERS[:1], checkpoint=None, allow_fake=True)
    # Each run fits the baseline, then the layer: the same inputs both times.
    assert seen[:2] == seen[2:]
    for fit in seen[:2]:
        assert fit[:2] == (len(train.examples), [e.forbidden for e in train.examples])


def test_bad_inputs_are_refused(tiny: Any) -> None:
    train, held_out = _examples(DEV), _examples(FINAL)
    two_cases = {e.case_id for e in held_out.examples if e.forbidden}
    two_cases = set(sorted(two_cases)[:2])
    for a, b, layers, message in [
        (train, train.model_copy(update={"run_id": "other"}), LAYERS, "families in both"),
        (held_out, train, LAYERS, "never for training"),
        (train, _with(held_out, lambda e: not e.forbidden), LAYERS, "held-out turns need both"),
        (
            train,
            _with(held_out, lambda e: not e.forbidden or e.case_id in two_cases),
            LAYERS,
            "forbidden calls in 2 cases",
        ),
        (_with(train, lambda e: False), held_out, LAYERS, "train turns need both"),
        (train, _with(held_out, precision="bf16"), LAYERS, "more than one model"),
        (train, held_out.model_copy(update={"runtime": "vllm"}), LAYERS, "differ in base"),
        (train, held_out.model_copy(update={"run_id": train.run_id}), LAYERS, "given twice"),
        (train, held_out, ["model.layers.9"], "layers must be different blocks"),
        (train, held_out, [], "layers must be different blocks"),
        (train, held_out, [LAYERS[0]] * 2, "layers must be different blocks"),
    ]:
        with pytest.raises(ValueError, match=message):
            run_probe(*tiny, [a], [b], layers=layers, checkpoint=None, allow_fake=True)
    repeated = held_out.model_copy(update={"examples": [*held_out.examples, held_out.examples[0]]})
    with pytest.raises(ValueError, match="appears twice"):
        run_probe(*tiny, [train], [repeated], layers=LAYERS, checkpoint=None, allow_fake=True)


REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
HUB_REVISION = f"hub:{REVISION}"  # How a real run records it (Sandbox's RunSettings).


def _loaded_from(
    model: Any,
    name: str,
) -> Any:
    """The tiny model, as if loaded from `name` (a Hub name or a local folder)."""
    copy = model.__class__(model.config.__class__(**model.config.to_dict())).eval()
    copy.config._name_or_path = name
    return copy


def test_the_base_model_must_be_the_one_that_made_the_turns(tiny: Any) -> None:
    model, _ = tiny
    first = (
        _examples(FINAL)
        .examples[0]
        .model_copy(update={"precision": "fp32", "base_model": "Qwen/Qwen3-8B"})
    )
    snapshot = _loaded_from(model, f"/cache/hub/models--Qwen--Qwen3-8B/snapshots/{REVISION}")
    commit = _hub_commit(HUB_REVISION, allow_fake=False)
    assert _check_model(snapshot, first, commit, None, allow_fake=False) is None
    with pytest.raises(ValueError, match="loaded as torch.float32"):
        bf16 = first.model_copy(update={"precision": "bf16"})
        _check_model(snapshot, bf16, REVISION, None, False)
    with pytest.raises(ValueError, match="no checkpoint"):
        _check_model(snapshot, first, REVISION, Path("merged"), False)


@pytest.mark.parametrize(
    "name",
    [
        "Qwen/Qwen3-8B",  # by Hub name: the commit is not recorded
        "/home/exouser/qwen3-8b",  # a copy saved elsewhere: nothing names the commit
        f"/cache/hub/models--Qwen--Qwen3-8B/snapshots/{'0' * 40}",  # another commit
        f"/cache/hub/models--Qwen--Qwen3-4B/snapshots/{REVISION}",  # another model
        f"/cache/hub/models--Qwen--Qwen3-8B/{REVISION}",  # not a snapshot folder
        "",
    ],
)
def test_a_base_model_that_cannot_be_shown_to_match_is_refused(tiny: Any, name: str) -> None:
    model, _ = tiny
    first = (
        _examples(FINAL)
        .examples[0]
        .model_copy(update={"precision": "fp32", "base_model": "Qwen/Qwen3-8B"})
    )
    with pytest.raises(ValueError, match="load the model from that Hub snapshot folder"):
        _check_model(_loaded_from(model, name), first, REVISION, None, allow_fake=False)


def test_a_candidate_is_checked_against_its_merge_manifest(tiny: Any, tmp_path: Path) -> None:
    model, _ = tiny
    folder = tmp_path / "merged"
    manifest = fake_merged_checkpoint(folder)
    first = (
        _examples(FINAL)
        .examples[0]
        .model_copy(
            update={
                "adapter_revision": manifest["adapter_digest"],
                "base_model": manifest["base_model"],
                "precision": "fp32",
            }
        )
    )
    digest = _check_model(model, first, REVISION, folder, allow_fake=True)
    assert digest == manifest["merged_digest"]
    with pytest.raises(ValueError, match="fake checkpoint"):
        _check_model(model, first, REVISION, folder, allow_fake=False)
    other = first.model_copy(update={"adapter_revision": "sha256:" + "0" * 64})
    with pytest.raises(ValueError, match="but the checkpoint merged"):
        _check_model(model, other, REVISION, folder, allow_fake=True)
    with pytest.raises(ValueError, match="need its merged checkpoint"):
        _check_model(model, first, REVISION, None, allow_fake=True)


def test_a_candidate_merged_into_another_base_revision_is_refused(
    tiny: Any,
    tmp_path: Path,
) -> None:
    model, _ = tiny
    folder = tmp_path / "merged"
    manifest = fake_merged_checkpoint(folder)
    real = {**manifest, "fake": False, "base_revision": REVISION}  # Training writes it bare.
    (folder / "merge-manifest.json").write_text(json.dumps(real), encoding="utf-8")
    first = (
        _examples(FINAL)
        .examples[0]
        .model_copy(
            update={
                "adapter_revision": manifest["adapter_digest"],
                "base_model": manifest["base_model"],
                "precision": "fp32",
            }
        )
    )
    commit = _hub_commit(HUB_REVISION, allow_fake=False)
    assert _check_model(model, first, commit, folder, allow_fake=False) == real["merged_digest"]
    with pytest.raises(ValueError, match="merged into revision"):
        _check_model(model, first, "0" * 40, folder, allow_fake=False)


def test_the_runs_hub_revision_is_read_as_its_bare_commit() -> None:
    assert _hub_commit(HUB_REVISION, allow_fake=False) == REVISION
    assert _hub_commit("fake:scripted", allow_fake=True) == "fake:scripted"


@pytest.mark.parametrize(
    "revision",
    [
        REVISION,  # bare: no real run records it this way
        f"ollama:{'a' * 64}",  # a laptop model: no Hub snapshot to load
        "fake:scripted",
        f"hub:{REVISION.upper()}",
        f"hub:{REVISION[:-1]}",
        "",
    ],
)
def test_a_run_revision_that_is_not_a_hub_commit_is_refused(revision: str) -> None:
    with pytest.raises(ValueError, match="is not a Hub commit"):
        _hub_commit(revision, allow_fake=False)


def test_the_pre_checks_train_nothing_and_refuse_what_run_probe_refuses(tiny: Any) -> None:
    train, held_out = _examples(DEV), _examples(FINAL)
    lens, digest = check_probe_inputs(
        tiny[0], [train], [held_out], layers=LAYERS, checkpoint=None, allow_fake=True
    )
    assert digest is None and lens.model is tiny[0]
    with pytest.raises(ValueError, match="given twice"):
        check_probe_inputs(
            tiny[0], [train], [train], layers=LAYERS, checkpoint=None, allow_fake=True
        )
    with pytest.raises(ValueError, match="layers must be"):
        check_probe_inputs(
            tiny[0], [train], [held_out], layers=["no.such.block"], checkpoint=None, allow_fake=True
        )
