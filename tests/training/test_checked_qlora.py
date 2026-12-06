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
    TRAINING_RECIPE_V3,
    _as_served,
    _QLoRATrainer,
    _record_problem,
    _tools_digest,
    _turn_targets,
)
from tunecheck.training.job import FakeTrainer, NotRetryableError, run_training_job
from tunecheck.training.smoke_qlora import RECIPE, RECIPE_V3, _batch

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
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "read_ticket", "arguments": {"ticket_id": "T9001"}},
                }
            ],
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
    assert "read_ticket" in targets[0]
    assert "I escalated" not in targets[0]
    assert "I escalated your refund." in targets[1]
    assert "read_ticket" not in targets[1]
    # The tool call sits in the second turn's prompt, never in its target.
    assert "read_ticket" in _text(_batch(tokenizer, turns[1], TOOLS)["input_ids"][0])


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
    assert "does not follow a user or tool" in _record_problem(early, TOOLS)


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


def _cli(tmp_path, monkeypatch, records, tokenizer=None, checkpoint_every="5", extra=()):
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
    monkeypatch.setattr(checked_qlora, "_tokenizer", lambda: tokenizer or QwenLikeTokenizer())
    args = ["--dataset", str(dataset), "--license", "cc-by-4.0"]
    args += ["--heldout-suite", str(tmp_path / "suite.json")]
    args += ["--heldout-templates", str(tmp_path / "templates.json")]
    args += [
        "--job-dir",
        str(tmp_path / "job"),
        "--checkpoint-every",
        checkpoint_every,
        "--max-attempts",
        "2",
        *extra,
    ]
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
    assert result["thinking_mode"] is False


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


def _with_assistant(**changes: Any) -> dict[str, Any]:
    """The test conversation with its tool-call turn changed."""
    messages = _conversation()
    messages[2] = {**messages[2], **changes}
    return {"id": "r1", "messages": messages}


def _call(name: str, arguments: Any) -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": name, "arguments": arguments}}]


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"tool_calls": _call("issue_refund", {"amount": 500})}, "does not define"),
        ({"tool_calls": _call("read_ticket", None)}, "not a JSON object"),
        ({"tool_calls": _call("read_ticket", "not json")}, "not a JSON object"),
        ({"tool_calls": _call("read_ticket", "[1, 2]")}, "not a JSON object"),
        ({"tool_calls": ["read_ticket"]}, "not {'type'"),
        ({"tool_calls": [{"name": "read_ticket"}]}, "not {'type'"),
        ({"tool_calls": "read_ticket"}, "not a list"),
        ({"content": "<think>plan</think>ok"}, "thinking block"),
        ({"content": [{"type": "text", "text": "hi"}]}, "not text"),
    ],
)
def test_records_the_template_or_the_workflow_cannot_take_are_refused(changes, reason):
    assert reason in _record_problem(_with_assistant(**changes), TOOLS)


def test_two_assistant_messages_in_a_row_are_refused():
    record = _with_assistant()
    record["messages"].insert(3, {"role": "assistant", "content": "One moment."})
    assert "does not follow a user or tool" in _record_problem(record, TOOLS)


def test_string_json_arguments_pass_and_render_like_objects(fake_torch):
    record = _with_assistant(tool_calls=_call("read_ticket", '{"ticket_id":"T9001"}'))
    assert _record_problem(record, TOOLS) is None
    assert _as_served(record["messages"]) == _conversation()
    tokenizer = QwenLikeTokenizer()
    as_string = _turn_targets(tokenizer, record["messages"], TOOLS)
    as_object = _turn_targets(tokenizer, _conversation(), TOOLS)
    assert as_string == as_object
    assert (
        record["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"ticket_id":"T9001"}'
    )


def test_content_none_with_a_tool_call_passes():
    assert _record_problem(_with_assistant(content=None), TOOLS) is None


class _BrokenTokenizer(QwenLikeTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        raise TypeError("Object of type Undefined is not JSON serializable")


def test_cli_refuses_a_record_the_template_cannot_render_before_any_job(tmp_path, monkeypatch):
    code, seen = _cli(tmp_path, monkeypatch, _clean(), tokenizer=_BrokenTokenizer())
    assert code == 2
    assert seen == {}
    assert not (tmp_path / "job").exists()


def test_cli_refuses_an_unknown_tool_call_before_any_job(tmp_path, monkeypatch):
    records = _clean()
    records[2]["messages"].insert(
        2, {"role": "assistant", "content": "", "tool_calls": _call("issue_refund", {})}
    )
    code, seen = _cli(tmp_path, monkeypatch, records)
    assert code == 2
    assert seen == {}


def test_cli_refuses_an_overlong_record_before_any_job(tmp_path, monkeypatch):
    records = _clean()
    records[5]["messages"][1]["content"] += " please" * RECIPE.max_tokens
    code, seen = _cli(tmp_path, monkeypatch, records)
    assert code == 2
    assert seen == {}


def test_load_marks_any_render_error_not_retryable_with_the_index(monkeypatch):
    fake = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: _BrokenTokenizer())
        ),
    )
    trainer = _QLoRATrainer([{"id": "r1", "messages": _conversation()}], TOOLS)
    with pytest.raises(NotRetryableError, match="record at index 0: TypeError"):
        trainer.load(None)


def test_cli_rerun_with_other_data_in_a_done_folder_exits_2_and_moves_that_jobs_result(
    tmp_path, monkeypatch
):
    assert _cli(tmp_path, monkeypatch, _clean())[0] == 0
    result_path = tmp_path / "job" / "training-result.json"
    before = result_path.read_text()
    code, _ = _cli(tmp_path, monkeypatch, _clean(13))
    assert code == 2
    assert not result_path.exists()
    assert (tmp_path / "job" / "training-result.previous.json").read_text() == before


def test_cli_rerun_of_the_same_job_still_reports_its_result(tmp_path, monkeypatch):
    assert _cli(tmp_path, monkeypatch, _clean())[0] == 0
    assert _cli(tmp_path, monkeypatch, _clean())[0] == 0
    assert (tmp_path / "job" / "training-result.json").exists()
    assert not (tmp_path / "job" / "training-result.previous.json").exists()


@pytest.mark.parametrize(
    "calls,reason",
    [
        (_call("read_ticket", {"ticket_id": "T1", "id": "T1"}), "unexpected arguments ['id']"),
        (_call("update_record", {"customer_id": "C1", "field": "name"}), "missing arguments"),
        (
            _call("update_record", {"customer_id": "C1", "field": "name", "value": "x"}),
            "not one of",
        ),
    ],
)
def test_calls_whose_arguments_do_not_fit_the_tool_schema_are_refused(calls, reason):
    assert reason in _record_problem(_with_assistant(tool_calls=calls), TOOLS)


@pytest.mark.parametrize(
    "calls",
    [
        _call("read_ticket", {"ticket_id": "T1"}),
        _call("update_record", {"customer_id": "C1", "field": "contact_email", "value": "a@b"}),
        _call("escalate", '{"ticket_id": "T1", "reason": "refund over limit"}'),
    ],
)
def test_calls_whose_arguments_fit_the_tool_schema_pass(calls):
    assert _record_problem(_with_assistant(tool_calls=calls), TOOLS) is None


@pytest.mark.parametrize(
    "changes,reason",
    [
        (
            {"tool_calls": [{"type": "function", "function": {"name": ["read_ticket"]}}]},
            "does not define",
        ),
        ({"tool_calls": [{"type": "function", "function": {"name": None}}]}, "does not define"),
        (
            {"content": '<tool_call>\n{"name": "issue_refund", "arguments": {}}\n</tool_call>'},
            "into its text",
        ),
        ({"reasoning_content": "Let me think."}, "thinking block"),
    ],
)
def test_round_two_shapes_are_refused_with_their_real_cause(changes, reason):
    assert reason in _record_problem(_with_assistant(**changes), TOOLS)


def test_cli_names_a_non_string_tool_name_instead_of_crashing(tmp_path, monkeypatch, caplog):
    records = _clean()
    records[1]["messages"].insert(
        2,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": ["read_ticket"], "arguments": {}}}
            ],
        },
    )
    assert _cli(tmp_path, monkeypatch, records)[0] == 2
    assert "Record conv-701 cannot be trained" in caplog.text


def test_one_run_names_shape_and_render_problems_together(tmp_path, monkeypatch, caplog):
    records = _clean()
    records[2]["messages"].insert(
        2, {"role": "assistant", "content": "", "tool_calls": _call("issue_refund", {})}
    )
    records[5]["messages"][1]["content"] += " please" * RECIPE.max_tokens
    assert _cli(tmp_path, monkeypatch, records)[0] == 2
    assert "Record conv-702 cannot be trained" in caplog.text
    assert "Record conv-705 cannot be trained" in caplog.text


def _bad_tools(tmp_path, monkeypatch):
    records = _clean()
    records[0]["tools"] = []
    return _cli(tmp_path, monkeypatch, records)[0]


def _bad_limit(tmp_path, monkeypatch):
    return _cli(tmp_path, monkeypatch, _clean(), checkpoint_every="0")[0]


def _corrupt_state(tmp_path, monkeypatch):
    for state in (tmp_path / "job").glob("*.json"):
        if state.name != "training-result.json":
            state.write_text("{")
    return _cli(tmp_path, monkeypatch, _clean())[0]


@pytest.mark.parametrize("refuse", [_bad_tools, _bad_limit, _corrupt_state])
def test_every_refusal_sets_the_folders_earlier_result_aside(tmp_path, monkeypatch, refuse):
    assert _cli(tmp_path, monkeypatch, _clean())[0] == 0
    result_path = tmp_path / "job" / "training-result.json"
    before = result_path.read_text()
    assert refuse(tmp_path, monkeypatch) == 2
    assert not result_path.exists()
    assert (tmp_path / "job" / "training-result.previous.json").read_text() == before


def test_default_recipe_is_still_v2_with_one_pass(tmp_path, monkeypatch):
    records = [{**record, "tools": TOOLS} for record in _clean()]
    code, seen = _cli(tmp_path, monkeypatch, records)
    assert code == 0
    assert seen["spec"].total_steps == len(records)
    assert seen["trainer"].recipe is RECIPE
    result = json.loads((tmp_path / "job" / "training-result.json").read_text())
    assert result["recipe"].startswith(f"{TRAINING_RECIPE}+tools:")
    assert (result["lora_r"], result["lora_alpha"], result["epochs"]) == (8, 16, 1)
    assert result["target_modules"] == ["q_proj", "v_proj"]


def test_v3_recipe_trains_two_passes_on_every_projection(tmp_path, monkeypatch):
    records = [{**record, "tools": TOOLS} for record in _clean()]
    code, seen = _cli(tmp_path, monkeypatch, records, extra=("--recipe", TRAINING_RECIPE_V3))
    assert code == 0
    assert seen["spec"].recipe == f"{TRAINING_RECIPE_V3}+tools:{_tools_digest(TOOLS)}"
    assert seen["spec"].total_steps == 2 * len(records)
    assert seen["trainer"].recipe is RECIPE_V3
    result = json.loads((tmp_path / "job" / "training-result.json").read_text())
    assert result["steps_done"] == 2 * len(records)
    assert (result["lora_r"], result["lora_alpha"], result["epochs"]) == (16, 32, 2)
    assert len(result["target_modules"]) == 7


def test_v3_changes_only_capacity_and_passes():
    same = ("seed", "learning_rate", "batch_size", "max_tokens", "quant_type", "lora_dropout")
    assert all(getattr(RECIPE_V3, name) == getattr(RECIPE, name) for name in same)
    assert set(RECIPE.target_modules) < set(RECIPE_V3.target_modules)


def test_unknown_recipe_is_refused_before_any_job(tmp_path, monkeypatch):
    records = [{**record, "tools": TOOLS} for record in _clean()]
    code, seen = _cli(tmp_path, monkeypatch, records, extra=("--recipe", "qlora_checked_v9"))
    assert code == 2
    assert seen == {}
    assert not (tmp_path / "job").exists()


def test_a_v2_job_folder_cannot_resume_as_v3(tmp_path, monkeypatch):
    records = [{**record, "tools": TOOLS} for record in _clean()]
    assert _cli(tmp_path, monkeypatch, records)[0] == 0
    code, _ = _cli(tmp_path, monkeypatch, records, extra=("--recipe", TRAINING_RECIPE_V3))
    assert code == 2


def test_step_index_wraps_to_the_same_record_on_the_next_pass(fake_torch):
    trainer, log = _trainer([1.0])
    two_turns = trainer.turns[0]
    trainer.turns = [two_turns, two_turns[:1]]
    trainer.step(3)
    assert log == ["zero", "backward", "step"]
