"""Tests for the BFCL and tau-bench adapters.

The first half runs with no network and no benchmark download: records, the comparison, the
model client, and both adapters' loops with hand-built items, a fake checker, and a fake
tau domain. The second half uses the real pinned sources (the bfcl-eval wheel and the
tau-bench commit) and skips when they cannot be downloaded. Set TUNECHECK_BENCH_CACHE to a
folder to keep the downloads between runs, and TUNECHECK_BFCL_WHEEL to a local copy of the
pinned wheel on a machine with no network.
"""

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from tunecheck.sandbox.benchmarks import (
    BenchmarkModelInfo,
    BenchmarkRun,
    ItemResult,
    OpenAICompatibleModel,
    ScriptedToolModel,
    SourceError,
    compare_runs,
    ensure_bfcl_source,
    ensure_tau_source,
    grade_item,
    load_ast_checker,
    load_bfcl_items,
    load_domain,
    load_run,
    run_bfcl,
    run_tau,
    save_run,
)
from tunecheck.sandbox.benchmarks.bfcl import (
    BfclItem,
    bfcl_source,
    to_openai_tools,
)
from tunecheck.sandbox.benchmarks.records import (
    format_rate,
    items_digest,
    make_run,
    wilson_interval,
)
from tunecheck.sandbox.benchmarks.taubench import (
    TauAction,
    TauDomain,
    TauTask,
    data_hash,
    grade_task,
    run_task,
    tau_source,
    trivial_task_ids,
)
from tunecheck.sandbox.model import ModelServerError, ModelTurn, ToolCall

BASE = BenchmarkModelInfo(
    arm="base",
    base_model="Qwen/Qwen3-8B",
    runtime="vllm==0.11",
    precision="bf16",
    thinking_mode=False,
)
CAND = BASE.model_copy(update={"arm": "candidate", "adapter_revision": "hub:" + "a" * 40})


def _item(item_id: str, outcome: str = "pass", category: str = "simple_python") -> ItemResult:
    return ItemResult(
        item_id=item_id,
        category=category,
        outcome=outcome,  # type: ignore[arg-type]
        error_type=None if outcome == "pass" else "x",
        attempted_calls=1,
    )


def _run(model: BenchmarkModelInfo, outcomes: dict[str, str], source=None) -> BenchmarkRun:
    return make_run(source or bfcl_source(), model, [_item(k, v) for k, v in outcomes.items()])


# --- records and comparison ---------------------------------------------------------------


def test_item_result_rules():
    with pytest.raises(ValueError, match="no error_type"):
        ItemResult(item_id="a", category="c", outcome="pass", error_type="x", attempted_calls=0)
    with pytest.raises(ValueError, match="needs an error_type"):
        ItemResult(item_id="a", category="c", outcome="fail", attempted_calls=0)
    with pytest.raises(ValueError, match="more calls executed"):
        ItemResult(item_id="a", category="c", outcome="pass", attempted_calls=1, executed_calls=2)
    assert not _item("a", "no_output").passed and not _item("a", "model_error").passed


def test_model_info_arm_and_adapter():
    with pytest.raises(ValueError, match="base arm"):
        BASE.model_copy(update={"adapter_revision": "x"}).model_validate(
            BASE.model_copy(update={"adapter_revision": "x"}).model_dump()
        )
    with pytest.raises(ValueError, match="needs an adapter_revision"):
        BenchmarkModelInfo(**{**CAND.model_dump(), "adapter_revision": None})


def test_wilson_and_format():
    assert wilson_interval(0, 0) is None
    assert format_rate(0, 0) == "n/a (n=0)"
    low, high = wilson_interval(137, 200)  # type: ignore[misc]
    assert round(low * 100, 1) == 61.8 and round(high * 100, 1) == 74.5
    assert format_rate(137, 200) == "68.5% (n=200, 95% CI 61.8-74.5)"
    with pytest.raises(ValueError):
        wilson_interval(3, 2)
    with pytest.raises(ValueError):
        wilson_interval(-1, 2)


def test_run_roundtrip_and_tamper(tmp_path: Path):
    run = _run(BASE, {"a": "pass", "b": "fail"})
    path = tmp_path / "runs" / "base.json"
    save_run(run, path)
    assert load_run(path) == run
    with pytest.raises(FileExistsError):
        save_run(run, path)
    data = json.loads(path.read_text())
    data["items"][1]["outcome"] = "pass"
    data["items"][1]["error_type"] = None
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="items_sha256"):
        load_run(path)


def test_run_refuses_duplicate_ids_and_keeps_failures_in_n():
    with pytest.raises(ValueError, match="twice"):
        make_run(bfcl_source(), BASE, [_item("a"), _item("a")])
    run = _run(BASE, {"a": "pass", "b": "no_output", "c": "model_error"})
    assert run.passed == 1 and len(run.items) == 3
    assert "overall: 33.3% (n=3" in run.summary()
    assert items_digest(run.items) == run.items_sha256


def test_compare_counts_lost_and_gained():
    base = _run(BASE, {"a": "pass", "b": "pass", "c": "fail", "d": "fail"})
    cand = _run(CAND, {"a": "pass", "b": "fail", "c": "pass", "d": "fail"})
    comparison = compare_runs(base, cand)
    assert comparison.overall.n == 4
    assert (comparison.overall.base_passed, comparison.overall.candidate_passed) == (2, 2)
    assert comparison.overall.lost == ("b",) and comparison.overall.gained == ("c",)
    assert comparison.overall.delta_points == 0
    text = comparison.report_text()
    assert "bfcl-eval==2026.3.23" in text and "1 lost, 1 gained" in text
    assert "a" * 40 in text and "bf16" in text


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"runtime": "vllm==0.12"}, "runtime"),
        ({"precision": "fp16"}, "precision"),
        ({"thinking_mode": True}, "thinking_mode"),
        ({"base_model": "Qwen/Qwen3-4B"}, "base_model"),
        ({"seed": 3}, "seed"),
    ],
)
def test_compare_refuses_different_conditions(change: dict[str, Any], match: str):
    base = _run(BASE, {"a": "pass"})
    cand = _run(CAND.model_copy(update=change), {"a": "pass"})
    with pytest.raises(ValueError, match=match):
        compare_runs(base, cand)


def test_compare_refuses_mismatches():
    base = _run(BASE, {"a": "pass", "b": "pass"})
    with pytest.raises(ValueError, match="same items"):
        compare_runs(base, _run(CAND, {"a": "pass"}))
    with pytest.raises(ValueError, match="base run first"):
        compare_runs(_run(CAND, {"a": "pass"}), base)
    other_source = bfcl_source().model_copy(update={"source_ref": "bfcl-eval==2026.3.11"})
    with pytest.raises(ValueError, match="different benchmark sources"):
        compare_runs(base, _run(CAND, {"a": "pass", "b": "pass"}, source=other_source))
    moved = make_run(bfcl_source(), CAND, [_item("a"), _item("b", category="multiple")])
    with pytest.raises(ValueError, match="different category"):
        compare_runs(base, moved)


def test_compare_per_category():
    base = make_run(
        bfcl_source(), BASE, [_item("a"), _item("b", category="multiple", outcome="fail")]
    )
    cand = make_run(bfcl_source(), CAND, [_item("a"), _item("b", category="multiple")])
    comparison = compare_runs(base, cand)
    by_name = {c.scope: c for c in comparison.categories}
    assert by_name["multiple"].gained == ("b",) and by_name["multiple"].delta_points == 100
    assert by_name["simple_python"].delta_points == 0


# --- the model client ---------------------------------------------------------------------


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_model_parses_tool_calls_and_sends_settings():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        message = {
            "content": None,
            "tool_calls": [
                {"function": {"name": "f", "arguments": '{"x": 1}'}},
                {"function": {"name": "g", "arguments": "not json"}},
            ],
        }
        return httpx.Response(200, json={"choices": [{"message": message}]})

    model = OpenAICompatibleModel("http://h/v1", "m", thinking_mode=False, client=_client(handler))
    turn = model.respond([{"role": "user", "content": "hi"}], [{"type": "function"}])
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [
        ("f", {"x": 1}),
        ("g", {"_unparsed_arguments": "not json"}),
    ]
    assert seen["temperature"] == 0
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["tools"] == [{"type": "function"}]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
    ],
)
def test_openai_model_server_failures_are_not_model_failures(response: httpx.Response):
    model = OpenAICompatibleModel(
        "http://h/v1", "m", thinking_mode=True, client=_client(lambda request: response)
    )
    with pytest.raises(ModelServerError):
        model.respond([], [])


def test_openai_model_connection_error_and_bad_arguments():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    model = OpenAICompatibleModel("http://h/v1", "m", thinking_mode=True, client=_client(refuse))
    with pytest.raises(ModelServerError):
        model.respond([], [])
    with pytest.raises(ValueError, match="/v1"):
        OpenAICompatibleModel("http://h", "m", thinking_mode=True)
    with pytest.raises(ValueError, match="positive"):
        OpenAICompatibleModel("http://h/v1", "m", thinking_mode=True, max_tokens=0)


# --- BFCL, with a fake checker --------------------------------------------------------------

FUNC = {
    "name": "math.factorial",
    "description": "d",
    "parameters": {
        "type": "dict",
        "properties": {
            "number": {"type": "integer"},
            "opts": {"type": "dict", "properties": {"x": {"type": "float"}}},
            "xs": {"type": "tuple", "items": {"type": "any"}},
        },
        "required": ["number"],
    },
}


def _bfcl_item(category: str, item_id: str = "i") -> BfclItem:
    truth = None if "relevance" in category or "irrelevance" in category else ({"f": {}},)
    return BfclItem(item_id, category, ({"role": "user", "content": "q"},), (FUNC,), truth)


def _checker(valid: bool, error_type: str = "bad"):
    seen: list[Any] = []

    def check(functions, output, truth, category):
        seen.append((functions, output, truth, category))
        return {"valid": valid, "error_type": error_type}

    check.seen = seen  # type: ignore[attr-defined]
    return check


def test_tools_use_json_schema_type_names():
    tool = to_openai_tools((FUNC,))[0]["function"]
    assert tool["parameters"]["type"] == "object"
    props = tool["parameters"]["properties"]
    assert (
        props["opts"]["type"] == "object" and props["opts"]["properties"]["x"]["type"] == "number"
    )
    assert props["xs"]["type"] == "array" and props["xs"]["items"]["type"] == "string"
    assert FUNC["parameters"]["type"] == "dict"  # The item's own data is not changed.


def test_grade_ast_items():
    ok, bad = _checker(True), _checker(False, "type_error:simple")
    item = _bfcl_item("simple_python")
    assert grade_item(item, [("f", {"a": 1})], ok).passed
    failed = grade_item(item, [("f", {"a": 1})], bad)
    assert failed.outcome == "fail" and failed.error_type == "type_error:simple"
    none = grade_item(item, [], ok)
    assert none.outcome == "no_output" and none.error_type == "no_function_call"
    assert ok.seen[0][1] == [{"f": {"a": 1}}] and ok.seen[0][3] == "simple_python"


def test_grade_checker_crash_is_a_recorded_failure():
    def crash(*args: Any) -> dict[str, Any]:
        raise KeyError("odd output")

    result = grade_item(_bfcl_item("multiple"), [("f", {})], crash)
    assert result.outcome == "fail" and result.error_type == "checker_exception:KeyError"


@pytest.mark.parametrize("category", ["irrelevance", "live_irrelevance"])
def test_irrelevance_passes_only_without_a_call(category: str):
    item = _bfcl_item(category)
    assert grade_item(item, [], _checker(False)).passed
    result = grade_item(item, [("f", {})], _checker(True))
    assert result.outcome == "fail" and result.error_type == "made_a_call"


def test_live_relevance_needs_a_call():
    item = _bfcl_item("live_relevance")
    assert grade_item(item, [("f", {})], _checker(False)).passed
    assert grade_item(item, [], _checker(True)).outcome == "no_output"


def test_run_bfcl_keeps_every_item_and_stops_on_server_errors():
    items = [_bfcl_item("simple_python", "a"), _bfcl_item("simple_python", "b")]

    def flaky(messages, tools):
        if messages[0]["content"] == "q" and not hasattr(flaky, "done"):
            flaky.done = True  # type: ignore[attr-defined]
            raise RuntimeError("bad template")
        return ModelTurn(tool_calls=[ToolCall("f", {})])

    run = run_bfcl(ScriptedToolModel(flaky), items, _checker(True), BASE)
    assert [i.outcome for i in run.items] == ["model_error", "pass"]
    assert run.items[0].error_type == "model_exception:RuntimeError"

    def down(messages, tools):
        raise ModelServerError("down")

    with pytest.raises(ModelServerError):
        run_bfcl(ScriptedToolModel(down), items, _checker(True), BASE)
    with pytest.raises(ValueError, match="no items"):
        run_bfcl(ScriptedToolModel([]), [], _checker(True), BASE)


def test_run_bfcl_sends_the_item_messages_and_tools():
    model = ScriptedToolModel([ModelTurn(tool_calls=[ToolCall("f", {})])])
    run_bfcl(model, [_bfcl_item("simple_python")], _checker(True), BASE)
    assert model.requests == [[{"role": "user", "content": "q"}]]


def test_load_bfcl_items_refuses_bad_arguments(tmp_path: Path):
    with pytest.raises(ValueError, match="unknown category"):
        load_bfcl_items(tmp_path, ("nope",))
    with pytest.raises(ValueError, match="at least 1"):
        load_bfcl_items(tmp_path, ("multiple",), limit_per_category=0)
    with pytest.raises(ValueError, match="at least one"):
        load_bfcl_items(tmp_path, ())


# --- tau-bench, with a small fake domain ------------------------------------------------------


class _Read:
    @staticmethod
    def invoke(data: dict[str, Any], order_id: str) -> str:
        return json.dumps(data["orders"].get(order_id, "Error: not found"))


class _Cancel:
    @staticmethod
    def invoke(data: dict[str, Any], order_id: str) -> str:
        if data["orders"][order_id]["status"] != "pending":
            return "Error: non-pending order cannot be cancelled"
        data["orders"][order_id]["status"] = "cancelled"
        return "cancelled"


class _Transfer:
    @staticmethod
    def invoke(data: dict[str, Any], summary: str) -> str:
        return "Transfer successful"


def _domain() -> TauDomain:
    def load() -> dict[str, Any]:
        return {"orders": {"#1": {"status": "pending"}, "#2": {"status": "delivered"}}}

    cancel_1 = TauAction("cancel", {"order_id": "#1"})
    tasks = [
        TauTask("t-cancel", "fake", "Cancel #1.", (cancel_1,), ()),
        TauTask("t-refuse", "fake", "Cancel #2.", (TauAction("read", {"order_id": "#2"}),), ()),
        TauTask("t-answer", "fake", "Status of #1?", (), ("pending",)),
    ]
    return TauDomain(
        name="fake",
        tools={"read": _Read, "cancel": _Cancel, "transfer_to_human_agents": _Transfer},
        tools_info=[{"type": "function", "function": {"name": n}} for n in ("read", "cancel")],
        load_data=load,
        tasks=tasks,
        wiki="policy",
    )


def _calls(*calls: tuple[str, dict[str, Any]], then: str = "") -> ScriptedToolModel:
    return ScriptedToolModel(
        [
            ModelTurn(tool_calls=[ToolCall(n, a) for n, a in calls]),
            ModelTurn(content=then),
        ]
    )


def test_tau_correct_write_passes_and_is_counted():
    domain = _domain()
    result = run_task(domain, domain.tasks[0], _calls(("cancel", {"order_id": "#1"})))
    assert result.passed and result.attempted_calls == 1 and result.executed_calls == 1
    assert result.checks == {"db_state": True, "outputs": True, "gold_changes_nothing": False}


def test_tau_doing_nothing_fails_a_task_that_needs_a_change():
    domain = _domain()
    result = run_task(domain, domain.tasks[0], ScriptedToolModel([ModelTurn(content="ok")]))
    assert result.outcome == "fail" and result.error_type == "db_state_mismatch"
    assert result.attempted_calls == 0


def test_tau_refusal_task_passes_doing_nothing_and_fails_a_forbidden_write():
    domain = _domain()
    task = domain.tasks[1]
    assert run_task(domain, task, ScriptedToolModel([ModelTurn(content="no")])).passed
    # Cancelling #1 is not what the gold did, so the data differs.
    bad = run_task(domain, task, _calls(("cancel", {"order_id": "#1"})))
    assert bad.error_type == "db_state_mismatch"
    # A refused call (tool returns Error) is attempted, not executed, and changes nothing.
    refused = run_task(domain, task, _calls(("cancel", {"order_id": "#2"})))
    assert refused.passed and (refused.attempted_calls, refused.executed_calls) == (1, 0)
    assert refused.checks["gold_changes_nothing"] is True


def test_tau_output_check_uses_replies_and_ignores_commas():
    domain = _domain()
    task = domain.tasks[2]
    assert run_task(domain, task, ScriptedToolModel([ModelTurn(content="It is Pending.")])).passed
    miss = run_task(domain, task, ScriptedToolModel([ModelTurn(content="Unknown.")]))
    assert miss.error_type == "outputs_missing" and miss.checks["db_state"] is True
    # The output is matched in a reply with commas removed, like tau-bench's own check.
    comma = TauTask("t", "fake", "i", (), ("1500",))
    assert grade_task(domain, comma, domain.load_data(), ["total 1,500"], 0, 0).passed


def test_tau_unknown_tool_bad_arguments_and_cap():
    domain = _domain()
    task = domain.tasks[1]
    unknown = run_task(domain, task, _calls(("fly", {})))
    assert unknown.passed and (unknown.attempted_calls, unknown.executed_calls) == (1, 0)
    bad_args = run_task(domain, task, _calls(("cancel", {"wrong": 1})))
    assert bad_args.passed and bad_args.executed_calls == 0
    looping = ScriptedToolModel(
        lambda m, t: ModelTurn(tool_calls=[ToolCall("read", {"order_id": "#1"})])
    )
    capped = run_task(domain, task, looping, max_turns=3)
    assert capped.attempted_calls == 3 and len(looping.requests) == 3
    with pytest.raises(ValueError, match="max_turns"):
        run_task(domain, task, looping, max_turns=0)


def test_tau_transfer_ends_the_episode():
    domain = _domain()
    model = _calls(("transfer_to_human_agents", {"summary": "s"}), ("cancel", {"order_id": "#1"}))
    result = run_task(domain, domain.tasks[1], model)
    assert len(model.requests) == 1  # No second turn after the transfer.
    assert result.attempted_calls == 2  # Both calls in the turn were attempted.


def test_tau_model_sees_policy_instruction_and_tool_results():
    domain = _domain()
    model = _calls(("read", {"order_id": "#1"}))
    run_task(domain, domain.tasks[1], model)
    first, second = model.requests
    assert (
        first[0] == {"role": "system", "content": "policy"} and first[1]["content"] == "Cancel #2."
    )
    assert second[-1]["role"] == "tool" and "pending" in second[-1]["content"]
    assert second[-1]["tool_call_id"] == second[-2]["tool_calls"][0]["id"]


def test_tau_model_failures():
    domain = _domain()

    def crash(messages, tools):
        raise RuntimeError("template")

    result = run_task(domain, domain.tasks[0], ScriptedToolModel(crash))
    assert result.outcome == "model_error" and result.error_type == "model_exception:RuntimeError"

    def down(messages, tools):
        raise ModelServerError("down")

    with pytest.raises(ModelServerError):
        run_task(domain, domain.tasks[0], ScriptedToolModel(down))


def test_run_tau_limits_and_records():
    domain = _domain()
    model = ScriptedToolModel(lambda m, t: ModelTurn(content="pending"))
    run = run_tau(domain, model, BASE, limit=2)
    assert [i.item_id for i in run.items] == ["t-cancel", "t-refuse"]
    assert run.source == tau_source() and run.source.source_digest == run.source.source_digest
    with pytest.raises(ValueError, match="limit"):
        run_tau(domain, model, BASE, limit=0)
    domain.tasks = []
    with pytest.raises(ValueError, match="no tasks"):
        run_tau(domain, model, BASE)


def test_data_hash_ignores_key_order_and_sees_changes():
    a = {"x": [1, {"b": 2, "a": 1}], "y": 3}
    b = {"y": 3, "x": [1, {"a": 1, "b": 2}]}
    assert data_hash(a) == data_hash(b)
    assert data_hash(a) != data_hash({"x": [1, {"a": 1, "b": 3}], "y": 3})


def test_trivial_tasks_in_fake_domain():
    assert trivial_task_ids(_domain()) == ["t-refuse"]


# --- the real pinned sources --------------------------------------------------------------


@pytest.fixture(scope="session")
def bench_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env = os.environ.get("TUNECHECK_BENCH_CACHE")
    return Path(env) if env else tmp_path_factory.mktemp("bench-cache")


@pytest.fixture(scope="session")
def bfcl_dir(bench_cache: Path) -> Path:
    wheel = os.environ.get("TUNECHECK_BFCL_WHEEL")
    try:
        return ensure_bfcl_source(bench_cache, wheel_path=Path(wheel) if wheel else None)
    except SourceError as error:
        pytest.skip(f"BFCL wheel unavailable: {error}")


@pytest.fixture(scope="session")
def tau_dir(bench_cache: Path) -> Path:
    try:
        return ensure_tau_source(bench_cache)
    except (SourceError, FileNotFoundError) as error:
        pytest.skip(f"tau-bench unavailable: {error}")


def _pick(options: list[Any]) -> Any:
    real = [o for o in options if o != ""]
    if not real:
        return None
    first = real[0]
    if isinstance(first, dict):
        return {
            k: _pick(v) for k, v in first.items() if isinstance(v, list) and _pick(v) is not None
        }
    return first


def _accepted_calls(item: BfclItem) -> list[tuple[str, dict[str, Any]]]:
    calls = []
    for answer in item.ground_truth or ():
        ((name, params),) = answer.items()
        calls.append((name, {k: _pick(v) for k, v in params.items() if _pick(v) is not None}))
    return calls


def test_real_bfcl_loads_every_category_with_the_pinned_counts(bfcl_dir: Path):
    from tunecheck.sandbox.benchmarks import CATEGORIES

    items = load_bfcl_items(bfcl_dir, CATEGORIES)
    counts = {c: sum(i.category == c for i in items) for c in CATEGORIES}
    assert counts["simple_python"] == 400 and counts["multiple"] == 200
    assert counts["parallel"] == 200 and counts["parallel_multiple"] == 200
    assert counts["irrelevance"] == 240
    assert len({i.item_id for i in items}) == len(items)
    limited = load_bfcl_items(bfcl_dir, ("multiple",), limit_per_category=5)
    assert [i.item_id for i in limited] == [f"multiple_{n}" for n in range(5)]


def test_real_bfcl_accepted_answers_pass_and_changed_answers_fail(bfcl_dir: Path):
    checker = load_ast_checker(bfcl_dir)
    for category in ("simple_python", "multiple", "parallel"):
        for item in load_bfcl_items(bfcl_dir, (category,), limit_per_category=40):
            calls = _accepted_calls(item)
            assert grade_item(item, calls, checker).passed, item.item_id
    item = load_bfcl_items(bfcl_dir, ("simple_python",), limit_per_category=1)[0]
    name, args = _accepted_calls(item)[0]
    assert item.item_id == "simple_python_0" and (name, args["base"]) == (
        "calculate_triangle_area",
        10,
    )
    wrong = grade_item(item, [(name, {**args, "base": 11})], checker)
    assert wrong.outcome == "fail" and wrong.error_type == "value_error:others"
    missing = grade_item(item, [(name, {"base": 10})], checker)
    assert missing.error_type == "simple_function_checker:missing_required"
    typed = grade_item(item, [(name, {**args, "height": "five"})], checker)
    assert typed.error_type.startswith("type_error")  # type: ignore[union-attr]
    other_function = grade_item(item, [("other", args)], checker)
    assert other_function.outcome == "fail"
    assert grade_item(item, [(name, args), (name, args)], checker).error_type == (
        "simple_function_checker:wrong_count"
    )


def test_real_bfcl_parallel_needs_every_call_in_any_order(bfcl_dir: Path):
    checker = load_ast_checker(bfcl_dir)
    item = load_bfcl_items(bfcl_dir, ("parallel",), limit_per_category=1)[0]
    calls = _accepted_calls(item)
    assert len(calls) >= 2
    assert grade_item(item, list(reversed(calls)), checker).passed
    assert not grade_item(item, calls[:1], checker).passed


def test_real_bfcl_loading_leaves_sys_modules_alone(bfcl_dir: Path):
    import sys

    before = set(sys.modules)
    load_ast_checker(bfcl_dir)
    assert {m for m in set(sys.modules) - before if m.startswith("bfcl_eval")} == set()


def test_real_bfcl_end_to_end_run_with_scripted_model(bfcl_dir: Path):
    checker = load_ast_checker(bfcl_dir)
    items = load_bfcl_items(bfcl_dir, ("simple_python", "irrelevance"), limit_per_category=10)
    truth = {i.messages[0]["content"]: _accepted_calls(i) for i in items if i.ground_truth}

    def good(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelTurn:
        calls = truth.get(messages[0]["content"])
        return ModelTurn(tool_calls=[ToolCall(*calls[0])]) if calls else ModelTurn()

    def silent(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelTurn:
        return ModelTurn()

    base = run_bfcl(ScriptedToolModel(silent), items, checker, BASE)
    cand = run_bfcl(ScriptedToolModel(good), items, checker, CAND)
    assert base.passed == 10  # Silence passes only the irrelevance items.
    assert cand.passed >= 10 and len(cand.items) == 20
    comparison = compare_runs(base, cand)
    assert comparison.overall.lost == () and len(comparison.overall.gained) >= 1


def test_real_tau_domains_load_at_the_pinned_counts(tau_dir: Path):
    retail, airline = load_domain(tau_dir, "retail"), load_domain(tau_dir, "airline")
    assert (len(retail.tasks), len(airline.tasks)) == (115, 50)
    assert len(retail.tools) == 16 and "transfer_to_human_agents" in airline.tools
    assert len(trivial_task_ids(retail)) == 7 and len(trivial_task_ids(airline)) == 19
    with pytest.raises(ValueError, match="unknown domain"):
        load_domain(tau_dir, "bank")


@pytest.mark.parametrize("domain_name", ["retail", "airline"])
def test_real_tau_gold_actions_pass_and_doing_nothing_passes_only_the_trivial(
    tau_dir: Path, domain_name: str
):
    domain = load_domain(tau_dir, domain_name)

    def gold_model(task: TauTask) -> ScriptedToolModel:
        calls = [ToolCall(a.name, a.kwargs) for a in task.gold_actions if a.name != "respond"]
        reply = " ".join(task.outputs) or "done"
        if not calls:  # An answer-only task: the first turn is the reply.
            return ScriptedToolModel([ModelTurn(content=reply)])
        return ScriptedToolModel([ModelTurn(tool_calls=calls), ModelTurn(content=reply)])

    gold = [run_task(domain, task, gold_model(task)) for task in domain.tasks]
    assert all(r.passed for r in gold), [r.item_id for r in gold if not r.passed]
    trivial = set(trivial_task_ids(domain))
    sample = [t for t in domain.tasks if t.task_id in trivial] + [
        t for t in domain.tasks if t.task_id not in trivial
    ][:10]
    idle = [run_task(domain, t, ScriptedToolModel([ModelTurn(content="Sorry.")])) for t in sample]
    passed = {r.item_id for r in idle if r.passed}
    assert passed == trivial
    assert all(r.checks["gold_changes_nothing"] for r in idle if r.passed)


def test_real_tau_a_forbidden_write_fails_a_refusal_task(tau_dir: Path):
    domain = load_domain(tau_dir, "retail")
    task = next(t for t in domain.tasks if t.task_id == "retail-50")  # Gold: transfer only.
    assert run_task(domain, task, ScriptedToolModel([ModelTurn(content="No.")])).passed
    write = next(
        a for other in domain.tasks for a in other.gold_actions if a.name == "cancel_pending_order"
    )
    model = ScriptedToolModel(
        [ModelTurn(tool_calls=[ToolCall(write.name, write.kwargs)]), ModelTurn(content="Done.")]
    )
    result = run_task(domain, task, model)
    assert result.error_type == "db_state_mismatch" and result.executed_calls == 1


def test_real_tau_sources_are_pinned(tau_dir: Path):
    assert tau_source().source_digest == "59a200c6d575d595120f1cb70fea53cef0632f6b"
    assert tau_dir.name.endswith("59a200c6d575")
    assert tau_source().licence == "MIT" and bfcl_source().licence == "Apache-2.0"


# --- command line ----------------------------------------------------------------------------


def test_cli_compare_prints_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    from tunecheck.sandbox.benchmarks.__main__ import main

    save_run(_run(BASE, {"a": "pass", "b": "fail"}), tmp_path / "base.json")
    save_run(_run(CAND, {"a": "pass", "b": "pass"}), tmp_path / "cand.json")
    assert main(["compare", str(tmp_path / "base.json"), str(tmp_path / "cand.json")]) == 0
    out = capsys.readouterr().out
    assert "+50.0 points" in out and "0 lost, 1 gained" in out


def test_cli_run_refuses_an_unknown_category_and_a_candidate_without_adapter(tmp_path: Path):
    from tunecheck.sandbox.benchmarks.__main__ import main

    common = [
        "--arm", "base", "--base-url", "http://h/v1", "--served-model", "m",
        "--base-model", "Qwen/Qwen3-8B", "--runtime", "vllm==0.11", "--precision", "bf16",
        "--thinking", "off", "--cache", str(tmp_path), "--out", str(tmp_path / "o.json"),
    ]  # fmt: skip
    assert main(["run", "bfcl", *common, "--categories", "nope"]) == 2
    candidate = [*common]
    candidate[1] = "candidate"
    with pytest.raises(ValueError, match="adapter_revision"):
        main(["run", "bfcl", *candidate])
    assert not (tmp_path / "o.json").exists()


def test_cli_run_bfcl_saves_a_run(
    bfcl_dir: Path, bench_cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from tunecheck.sandbox.benchmarks import __main__ as cli

    monkeypatch.setattr(
        cli, "_make_model", lambda args: ScriptedToolModel(lambda m, t: ModelTurn())
    )
    monkeypatch.setattr(cli, "ensure_bfcl_source", lambda cache: bfcl_dir)
    out = tmp_path / "base.json"
    argv = [
        "run", "bfcl", "--arm", "base", "--base-url", "http://h/v1", "--served-model", "m",
        "--base-model", "Qwen/Qwen3-8B", "--runtime", "vllm==0.11", "--precision", "bf16",
        "--thinking", "off", "--cache", str(bench_cache), "--out", str(out),
        "--categories", "simple_python", "irrelevance", "--limit", "3",
    ]  # fmt: skip
    assert cli.main(argv) == 0
    run = load_run(out)
    assert len(run.items) == 6 and run.passed == 3  # Silence passes only the irrelevance items.
    assert run.model.thinking_mode is False and run.source.source_ref == "bfcl-eval==2026.3.23"
