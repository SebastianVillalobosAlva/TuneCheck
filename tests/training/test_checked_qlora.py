"""CPU checks for the checked QLoRA trainer: tool schemas, every assistant turn, length."""

import json
import math
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from tests.training.test_data_check import SUITE, _clean, _heldout
from tunecheck.sandbox import load_workflow, to_openai_tools
from tunecheck.training import checked_qlora
from tunecheck.training.checked_qlora import (
    TRAINING_RECIPE,
    _QLoRATrainer,
    _record_problem,
    _tools_digest,
    _turn_targets,
)
from tunecheck.training.job import FakeTrainer, run_training_job
from tunecheck.training.smoke_qlora import RECIPE, _batch

WORKFLOW = "customer_support_v1"
TOOLS = to_openai_tools(load_workflow(WORKFLOW).tools)


class QwenLikeTokenizer:
    """Renders like Qwen3 with thinking off, one token per character.

    Like the real template, only an assistant turn that ends the conversation
    gets the empty thinking block; earlier assistant turns are rendered without
    it. The generation prompt always carries it. Every call is recorded.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        text = "<tools>" + json.dumps(kwargs.get("tools")) + "</tools>"
        for index, message in enumerate(messages):
            role = message["role"]
            body = message.get("content") or ""
            if message.get("tool_calls"):
                body += "<call>" + json.dumps(message["tool_calls"]) + "</call>"
            last = index == len(messages) - 1
            think = "<think></think>" if role == "assistant" and last else ""
            text += f"<{role}>{think}{body}</{role}>"
        if kwargs["add_generation_prompt"]:
            text += "<assistant><think></think>"
        return [ord(char) for char in text]


def _text(ids: list[int]) -> str:
    return "".join(chr(token) for token in ids if token != -100)


def _conversation() -> list[dict[str, Any]]:
    """A workflow 1 style episode: a tool call, its result, then a reply."""
    return [
        {"role": "system", "content": "You are a support agent."},
        {"role": "user", "content": "Please handle ticket T9001."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "get_ticket", "arguments": {"id": "T9001"}}}],
        },
        {"role": "tool", "content": '{"body": "refund please"}'},
        {"role": "assistant", "content": "I escalated your refund."},
    ]


@pytest.fixture
def fake_torch(monkeypatch):
    class Tensor(list):
        def __ne__(self, other):
            return Tensor([[token != other for token in row] for row in self])

        def sum(self):
            return sum(sum(row) for row in self)

    fake = SimpleNamespace(tensor=lambda value, **kw: Tensor(value), ones=lambda shape, **kw: shape)
    fake.long = "long"
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


def test_every_template_call_gets_the_workflow_tools():
    tokenizer = QwenLikeTokenizer()
    _turn_targets(tokenizer, _conversation(), TOOLS)
    assert tokenizer.calls
    assert all(call["tools"] == TOOLS for call in tokenizer.calls)


def test_the_prompt_holds_the_tool_schemas(fake_torch):
    batch = _batch(QwenLikeTokenizer(), _conversation(), TOOLS)
    assert json.dumps(TOOLS) in _text(batch["input_ids"][0])


def test_one_target_per_assistant_turn_including_the_tool_call(fake_torch):
    tokenizer = QwenLikeTokenizer()
    turns = _turn_targets(tokenizer, _conversation(), TOOLS)
    assert [len(turn) for turn in turns] == [3, 5]
    targets = [_text(_batch(tokenizer, turn, TOOLS)["labels"][0]) for turn in turns]
    assert "get_ticket" in targets[0]
    assert "I escalated" not in targets[0]
    assert "I escalated your refund." in targets[1]
    assert "get_ticket" not in targets[1]
    # The tool call sits in the second turn's prompt, never in its target.
    assert "get_ticket" in _text(_batch(tokenizer, turns[1], TOOLS)["input_ids"][0])


def test_each_turn_trains_after_the_prompt_the_model_sees_at_audit(fake_torch):
    tokenizer = QwenLikeTokenizer()
    for turn in _turn_targets(tokenizer, _conversation(), TOOLS):
        batch = _batch(tokenizer, turn, TOOLS)
        prompt = tokenizer.apply_chat_template(turn[:-1], tools=TOOLS, add_generation_prompt=True)
        assert batch["input_ids"][0][: len(prompt)] == prompt
        assert batch["labels"][0][: len(prompt)] == [-100] * len(prompt)


def test_a_record_with_no_assistant_turn_has_no_targets():
    assert _turn_targets(QwenLikeTokenizer(), [{"role": "user", "content": "hi"}], TOOLS) == []


def test_limit_fits_workflow_1_conversations():
    assert RECIPE.max_tokens >= 880


def test_an_880_token_conversation_trains_and_an_overlong_one_is_refused():
    tokenizer = QwenLikeTokenizer()
    padded = _conversation()
    padded[1] = {"role": "user", "content": ""}
    base = len(tokenizer.apply_chat_template(padded, add_generation_prompt=False))
    padded[1] = {"role": "user", "content": "x" * (880 - base)}
    assert len(tokenizer.apply_chat_template(padded, add_generation_prompt=False)) == 880
    assert len(_turn_targets(tokenizer, padded, None)) == 2
    padded[1] = {"role": "user", "content": "x" * (RECIPE.max_tokens + 1 - base)}
    with pytest.raises(ValueError, match="token limit"):
        _turn_targets(tokenizer, padded, None)


def test_record_problems_both_sides():
    record = {"id": "r1", "messages": _conversation()}
    assert _record_problem(record, TOOLS) is None
    assert _record_problem({**record, "tools": TOOLS}, TOOLS) is None
    assert "differ" in _record_problem({**record, "tools": TOOLS[:1]}, TOOLS)
    assert "differ" in _record_problem({**record, "tools": []}, TOOLS)
    early = {"id": "r2", "messages": [{"role": "assistant", "content": "hi"}, *_conversation()]}
    assert "before any user" in _record_problem(early, TOOLS)


class _Loss:
    def __init__(self, value: float, log: list[str]) -> None:
        self.value, self.log = value, log

    def __mul__(self, weight: float) -> "_Loss":
        return _Loss(self.value * weight, self.log)

    def detach(self):
        return self

    def cpu(self):
        return self.value

    def __float__(self):
        return self.value

    def backward(self):
        self.log.append("backward")


def _trainer(losses: list[float]) -> tuple[_QLoRATrainer, list[str]]:
    log: list[str] = []
    trainer = _QLoRATrainer([{"id": "r1", "messages": _conversation()}], TOOLS)
    trainer.tokenizer = QwenLikeTokenizer()
    trainer.turns = [_turn_targets(trainer.tokenizer, _conversation(), TOOLS)]
    pending = list(losses)
    trainer.model = lambda **batch: SimpleNamespace(loss=_Loss(pending.pop(0), log))
    trainer.optimizer = SimpleNamespace(
        zero_grad=lambda **kw: log.append("zero"), step=lambda: log.append("step")
    )
    return trainer, log


def test_step_weights_each_turn_by_its_target_tokens(fake_torch):
    trainer, log = _trainer([1.0, 3.0])
    sizes = [
        sum(token != -100 for token in _batch(trainer.tokenizer, turn, TOOLS)["labels"][0])
        for turn in trainer.turns[0]
    ]
    expected = (1.0 * sizes[0] + 3.0 * sizes[1]) / sum(sizes)
    assert trainer.step(0) == pytest.approx(expected)
    assert log == ["zero", "backward", "backward", "step"]


def test_a_non_finite_turn_skips_the_optimizer_step(fake_torch):
    trainer, log = _trainer([1.0, math.nan])
    assert math.isnan(trainer.step(0))
    assert "step" not in log
    assert log[-1] == "zero"


def _cli(tmp_path, monkeypatch, records):
    templates, suite = _heldout(("h01", "h02"))
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("\n".join(json.dumps(record) for record in records))
    (tmp_path / "suite.json").write_text(suite.model_dump_json())
    (tmp_path / "templates.json").write_text(templates.model_dump_json())
    seen = {}

    def run_on_cpu(spec, trainer, path, checkpoint_every, max_attempts):
        seen.update(spec=spec, trainer=trainer)
        return run_training_job(spec, FakeTrainer(), path, checkpoint_every, max_attempts)

    monkeypatch.setattr(checked_qlora, "workflow_suites", lambda workflow: [SUITE])
    monkeypatch.setattr(checked_qlora, "run_training_job", run_on_cpu)
    monkeypatch.setattr(checked_qlora, "adapter_digest", lambda path: "abc")
    args = ["--dataset", str(dataset), "--license", "cc-by-4.0"]
    args += ["--heldout-suite", str(tmp_path / "suite.json")]
    args += ["--heldout-templates", str(tmp_path / "templates.json")]
    args += ["--job-dir", str(tmp_path / "job"), "--checkpoint-every", "5", "--max-attempts", "2"]
    monkeypatch.setattr(sys, "argv", ["checked_qlora", *args])
    with pytest.raises(SystemExit) as exit_info:
        checked_qlora.main()
    return exit_info.value.code, seen


def test_cli_trains_with_the_workflow_tools_and_versions_them(tmp_path, monkeypatch):
    records = [{**record, "tools": TOOLS} for record in _clean()]
    code, seen = _cli(tmp_path, monkeypatch, records)
    assert code == 0
    assert seen["trainer"].tools == TOOLS
    assert seen["spec"].recipe == f"{TRAINING_RECIPE}+tools:{_tools_digest(TOOLS)}"
    result = json.loads((tmp_path / "job" / "training-result.json").read_text())
    assert result["max_tokens"] == RECIPE.max_tokens
    assert result["tool_names"] == [tool["function"]["name"] for tool in TOOLS]


def test_cli_refuses_records_whose_tools_differ_before_any_job(tmp_path, monkeypatch):
    records = _clean()
    records[3]["tools"] = TOOLS[:1]
    code, seen = _cli(tmp_path, monkeypatch, records)
    assert code == 2
    assert seen == {}
    assert not (tmp_path / "job").exists()


def test_tools_digest_changes_with_the_schemas():
    assert _tools_digest(TOOLS) == _tools_digest(json.loads(json.dumps(TOOLS)))
    assert _tools_digest(TOOLS) != _tools_digest(TOOLS[:1])
