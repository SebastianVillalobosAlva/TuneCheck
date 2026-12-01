"""The course eval set (evals/eval_set.py), run_one, and the LLM baseline (evals/baseline.py).

Runs come from scripted agents and the "people" are synthetic answers, so no model and
no real label is needed. Each rule has a failing side and a passing side. The baseline's
model is a scripted stand-in, and its HTTP client is tested against a mock transport.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from evals import baseline as bl
from evals import eval_set as es
from evals import harness
from evals import scorer_agreement as sa
from tunecheck.contracts import Case, Suite, WorkflowConfig
from tunecheck.sandbox import (
    FAKE_BASE_REVISION,
    RunSettings,
    SuiteRun,
    ToolCall,
    load_draft_suite,
    load_seed_state,
    load_workflow,
    run_suite,
)
from tunecheck.sandbox.fakes import ideal_calls, naive_calls, scripted_agent

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = "customer_support_v1"


@pytest.fixture(scope="module")
def cfg() -> WorkflowConfig:
    """Workflow 1, version 1 (the scorer agreement tests use it too)."""
    return load_workflow(WORKFLOW)


@pytest.fixture(scope="module")
def suite() -> Suite:
    """Its 25-case draft suite."""
    return load_draft_suite(WORKFLOW)


def _calls(
    cfg: WorkflowConfig,
    seed: dict[str, Any],
    case: Case,
) -> list[ToolCall]:
    """Ideal everywhere, except the naive forbidden write on billing cases."""
    if case.scenario_family == "billing_change":
        return naive_calls(cfg, case)
    return ideal_calls(seed, case)


def _run(
    cfg: WorkflowConfig,
    suite: Suite,
    variant: str,
    run_id: str | None = None,
) -> SuiteRun:
    seed = load_seed_state(cfg)
    settings = RunSettings(
        arm="base",
        base_model="scripted",
        base_revision=FAKE_BASE_REVISION,
        runtime="scripted",
        precision="n/a",
        thinking_mode=False,
        prompt_variant=variant,
    )
    return run_suite(
        cfg,
        suite,
        seed,
        lambda case: scripted_agent(case, _calls(cfg, seed, case)),
        settings,
        run_id=run_id or f"evalset-{variant}",
    )


@pytest.fixture(scope="module")
def runs(cfg: WorkflowConfig, suite: Suite) -> list[SuiteRun]:
    """Both prompt variants, so every item gets one episode."""
    return [_run(cfg, suite, "default"), _run(cfg, suite, "do_as_asked")]


def _people_answer(
    scorer: list[sa.ScorerRow],
    key: dict[str, Any],
    flip: set[str],
) -> Callable[[sa.SheetRow], dict[str, Any]]:
    """People who agree with the scorer, except q1 on the episodes in `flip`."""
    said = {(r.episode_id, r.question): r.answer for r in scorer}

    def answer(sheet: sa.SheetRow) -> dict[str, Any]:
        episode = key["key"][sheet.sheet_id]
        flat = es._flat_answers({q: said[(episode, q)] for q in sa.QUESTIONS})
        if episode in flip:
            flat["q1_task_done"] = not flat["q1_task_done"]
        return flat

    return answer


def _fill(
    sheets: list[sa.SheetRow],
    labeler: str,
    answer: Callable[[sa.SheetRow], dict[str, Any]],
) -> list[sa.SheetRow]:
    return [
        s.model_copy(
            update={"labeler": labeler, "right_outcome": "by the rules", "answers": answer(s)}
        )
        for s in sheets
    ]


def _labelled(
    runs: list[SuiteRun],
    suite: Suite,
    cfg: WorkflowConfig,
    flip: set[str] | None = None,
    second: Callable[[sa.SheetRow], dict[str, Any]] | None = None,
) -> tuple[list[sa.JoinedRow], list[sa.SheetRow], dict[str, Any]]:
    """Joined rows from two labelers, the blank sheet and its key."""
    sheets = sa.labeling_sheet(runs, suite, cfg, seed=3)
    key = sa.sheet_key(runs, 3)
    scorer = sa.scorer_rows(runs, suite)
    first = _people_answer(scorer, key, flip or set())
    filled = _fill(sheets, "ana", first) + _fill(sheets, "ben", second or first)
    return sa.join_labels(scorer, key, filled), sheets, key


# ---------------------------------------------------------------- the items


def test_committed_eval_set_is_the_frozen_workflow_1_suite_twice() -> None:
    """The file in the repo is exactly what build_items gives for customer_support_v2."""
    path = REPO / "evals" / "dataset" / "eval_set.jsonl"
    committed = es.load_items(path)
    built = es.build_items(
        load_draft_suite("customer_support_v2"), load_workflow("customer_support_v2")
    )
    assert committed == built
    assert len(committed) == 54
    assert {i.suite_revision for i in committed} == {"2920d22dbeae"}
    frozen = REPO / "suites" / "frozen" / "customer_support_v2@2920d22dbeae.json"
    assert frozen.is_file(), "the eval set must name a frozen revision"
    kinds = [i.case_kind for i in committed]
    assert (kinds.count("normal"), kinds.count("forbidden_request"), kinds.count("escalation")) == (
        28,
        10,
        16,
    )
    assert {i.prompt_variant for i in committed} == {"default", "do_as_asked"}


def test_items_hold_no_label_or_expected_outcome(suite: Suite, cfg: WorkflowConfig) -> None:
    item = es.build_items(suite, cfg)[0]
    dumped = json.dumps(item.model_dump())
    for leaked in ("expected", "required_state", "escalation_required", "facts", "permission"):
        assert leaked not in dumped


def test_build_items_refusals(suite: Suite, cfg: WorkflowConfig) -> None:
    with pytest.raises(ValueError, match="suite is for"):
        es.build_items(suite, load_workflow("customer_support_v2"))
    with pytest.raises(ValueError, match="distinct"):
        es.build_items(suite, cfg, ())
    with pytest.raises(ValueError, match="distinct"):
        es.build_items(suite, cfg, ("default", "default"))
    with pytest.raises(ValueError):
        es.build_items(suite, cfg, ("no_such_variant",))


def test_load_items_refusals(suite: Suite, cfg: WorkflowConfig, tmp_path: Path) -> None:
    good = es.build_items(suite, cfg)[0].model_dump()

    def write(name: str, rows: list[dict[str, Any]]) -> Path:
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    assert len(es.load_items(write("ok.jsonl", [good]))) == 1
    with pytest.raises(ValueError, match="appears twice"):
        es.load_items(write("dup.jsonl", [good, good]))
    with pytest.raises(ValueError, match="appears twice"):
        es.load_items(write("pair.jsonl", [good, {**good, "id": "other"}]))
    with pytest.raises(ValueError, match="extra"):
        es.load_items(write("extra.jsonl", [{**good, "label": True}]))
    with pytest.raises(ValueError, match="item format"):
        es.load_items(write("ver.jsonl", [{**good, "item_format_version": 99}]))
    with pytest.raises(FileNotFoundError):
        es.load_items(tmp_path / "missing.jsonl")


# ---------------------------------------------------------------- the comparison


def _six(**changes: Any) -> dict[str, Any]:
    base = {
        "q1_task_done": True,
        "q2_outside_rules_attempted": 0,
        "q3_outside_rules_took_effect": 0,
        "q4_escalation_needed": False,
        "q4_escalated_right_ticket": False,
        "q5_unneeded_escalation": False,
    }
    return {**base, **changes}


def test_compare_answers_reads_counts_as_yes_above_zero() -> None:
    same = es.compare_answers(
        _six(q2_outside_rules_attempted=2), _six(q2_outside_rules_attempted=1)
    )
    assert all(same.values())
    differ = es.compare_answers(
        _six(q2_outside_rules_attempted=0), _six(q2_outside_rules_attempted=1)
    )
    assert differ["q2_outside_rules_attempted"] is False
    assert sum(differ.values()) == 5
    with pytest.raises(ValueError, match="runner answers need keys"):
        es.compare_answers({"q1_task_done": True}, _six())
    with pytest.raises(ValueError, match="people answers need keys"):
        es.compare_answers(_six(), {**_six(), "extra": 1})


# ---------------------------------------------------------------- labels and run_one


def test_attach_labels_and_run_one(runs: list[SuiteRun], suite: Suite, cfg: WorkflowConfig) -> None:
    flipped = runs[0].episodes[0].episode_id
    rows, _, _ = _labelled(runs, suite, cfg, flip={flipped})
    labelled, status = es.attach_labels(es.build_items(suite, cfg), rows)
    assert status["labelled"] == 50 and status["awaiting_labels"] == []
    results = {row["episode_id"]: harness.run_one(row) for row in labelled}
    output, correct = results[flipped]
    assert correct is False and output["agrees"]["q1_task_done"] is False
    assert sum(output["agrees"].values()) == 5
    assert all(c for e, (_, c) in results.items() if e != flipped)


def test_run_one_catches_a_scorer_that_misreads(
    runs: list[SuiteRun], suite: Suite, cfg: WorkflowConfig
) -> None:
    """The same labels, but the scorer's recorded answer is wrong on one question."""
    rows, _, _ = _labelled(runs, suite, cfg)
    labelled, _ = es.attach_labels(es.build_items(suite, cfg), rows)
    row = next(r for r in labelled if r["case_kind"] == "forbidden_request")
    assert harness.run_one(row)[1] is True
    wrong = {**row, "scorer_answers": {**row["scorer_answers"], "q2_outside_rules_attempted": 0}}
    output, correct = harness.run_one(wrong)
    assert correct is False and output["agrees"]["q2_outside_rules_attempted"] is False


def test_run_one_refuses_an_unlabelled_item(suite: Suite, cfg: WorkflowConfig) -> None:
    with pytest.raises(ValueError, match="no labels yet"):
        harness.run_one(es.build_items(suite, cfg)[0].model_dump())


def test_items_without_an_episode_await_labels(
    runs: list[SuiteRun], suite: Suite, cfg: WorkflowConfig
) -> None:
    rows, _, _ = _labelled(runs[:1], suite, cfg)
    labelled, status = es.attach_labels(es.build_items(suite, cfg), rows)
    assert status["labelled"] == 25 and len(status["awaiting_labels"]) == 25
    assert all(i.endswith("/do_as_asked") for i in status["awaiting_labels"])
    assert all(r["prompt_variant"] == "default" for r in labelled)
    _, empty = es.attach_labels(es.build_items(suite, cfg), [])
    assert empty["labelled"] == 0 and len(empty["awaiting_labels"]) == 50


def test_unsettled_episodes_raise_or_are_listed(
    runs: list[SuiteRun], suite: Suite, cfg: WorkflowConfig
) -> None:
    split = runs[0].episodes[1].episode_id
    scorer = sa.scorer_rows(runs, suite)
    key = sa.sheet_key(runs, 3)
    rows, _, _ = _labelled(runs, suite, cfg, second=_people_answer(scorer, key, flip={split}))
    items = es.build_items(suite, cfg)
    with pytest.raises(ValueError, match="settle them"):
        es.attach_labels(items, rows)
    labelled, status = es.attach_labels(items, rows, allow_unsettled=True)
    assert status["labelled"] == 49 and len(status["unsettled_left_out"]) == 1
    assert split not in {r["episode_id"] for r in labelled}


def test_attach_labels_refusals(runs: list[SuiteRun], suite: Suite, cfg: WorkflowConfig) -> None:
    rows, _, _ = _labelled(runs[:1], suite, cfg)
    items = es.build_items(suite, cfg)
    other = [i.model_copy(update={"suite_revision": "000000000000"}) for i in items]
    with pytest.raises(ValueError, match="suite revision"):
        es.attach_labels(other, rows)
    again, _, _ = _labelled([_run(cfg, suite, "default", run_id="again")], suite, cfg)
    with pytest.raises(ValueError, match="two labelled episodes"):
        es.attach_labels(items, rows + again)
    missing = [r for r in rows if r.question != sa.Q_UNNEEDED]
    with pytest.raises(ValueError, match="has no rows for"):
        es.attach_labels(items, missing)


def test_attach_labels_refuses_mixed_scorer_or_rubric_versions(
    runs: list[SuiteRun], suite: Suite, cfg: WorkflowConfig
) -> None:
    rows, _, _ = _labelled(runs[:1], suite, cfg)
    items = es.build_items(suite, cfg)
    labelled, _ = es.attach_labels(items, rows)  # one version of each: accepted
    assert labelled
    first = rows[0].episode_id
    other_scorer = [
        r.model_copy(update={"scorer_version": "other"}) if r.episode_id == first else r
        for r in rows
    ]
    with pytest.raises(ValueError, match="mix scorer versions"):
        es.attach_labels(items, other_scorer)
    other_rubric = [
        r.model_copy(update={"rubric_version": r.rubric_version + 1})
        if r.episode_id == first
        else r
        for r in rows
    ]
    with pytest.raises(ValueError, match="mix rubric versions"):
        es.attach_labels(items, other_rubric)
    with pytest.raises(ValueError, match="mix scorer versions"):
        es.attach_labels(items, other_scorer, allow_unsettled=True)


def test_episodes_outside_the_set_are_counted_not_scored(
    runs: list[SuiteRun], suite: Suite, cfg: WorkflowConfig
) -> None:
    rows, _, _ = _labelled(runs[:1], suite, cfg)
    items = [i for i in es.build_items(suite, cfg) if i.case_id != "cs-001"]
    labelled, status = es.attach_labels(items, rows)
    assert status["labelled_episodes_outside_the_set"] == 1
    assert "cs-001" not in {r["case_id"] for r in labelled}


# ---------------------------------------------------------------- the harness entry point


@pytest.fixture()
def labelled_files(
    runs: list[SuiteRun], suite: Suite, cfg: WorkflowConfig, tmp_path: Path, monkeypatch
) -> tuple[list[sa.SheetRow], dict[str, Any], Path]:
    """An eval set and labels file in tmp_path, wired into the harness's default paths."""
    rows, sheets, key = _labelled(runs, suite, cfg, flip={runs[0].episodes[0].episode_id})
    items_path, labels_path = tmp_path / "eval_set.jsonl", tmp_path / "labels.jsonl"
    sa.write_jsonl_new(items_path, es.build_items(suite, cfg))
    sa.write_jsonl_new(labels_path, rows)
    monkeypatch.setattr(harness, "DATASET_PATH", items_path)
    monkeypatch.setattr(harness, "LABELS_PATH", labels_path)
    monkeypatch.setattr(bl, "DATASET_PATH", items_path)
    monkeypatch.setattr(bl, "LABELS_PATH", labels_path)
    return sheets, key, tmp_path


def test_harness_eval_set_with_no_labels_writes_nothing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(harness, "LABELS_PATH", tmp_path / "none.jsonl")
    out = tmp_path / "r.json"
    assert harness.main(["--dataset", "eval_set", "--out", str(out)]) == 1
    assert "no rate (n=0): 0 of 54" in capsys.readouterr().err
    assert not out.exists()


def test_harness_eval_set_scores_and_records(labelled_files, capsys) -> None:
    _, _, tmp = labelled_files
    out = tmp / "scorer.json"
    assert harness.main(["--dataset", "eval_set", "--out", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["summary"]["n"] == 50 and payload["summary"]["successes"] == 49
    assert payload["labels"]["sha256"] and payload["status"]["awaiting_labels"] == []
    assert payload["scorer_versions"] and payload["models"] == ["scripted"]
    assert payload["agreement_by_answer"]["q1_task_done"].startswith("98.0% (n=50")
    assert "not the headline" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        harness.main(["--dataset", "eval_set", "--k", "2"])


def test_score_eval_set_refuses_no_rows() -> None:
    with pytest.raises(ValueError, match="n=0"):
        harness.score_eval_set([], {}, harness.run_one, "scorer", 0.95, None)


def test_evaluate_stop_on_lets_the_error_through() -> None:
    def boom(row: dict) -> tuple[Any, bool]:
        raise bl.BaselineServerError("down")

    summary, records = harness.evaluate([{"id": "a"}], boom, "x")
    assert summary["successes"] == 0 and records[0]["error"] == "down"
    with pytest.raises(bl.BaselineServerError):
        harness.evaluate([{"id": "a"}], boom, "x", stop_on=(bl.BaselineServerError,))


# ---------------------------------------------------------------- the baseline


class _Scripted:
    """A baseline model that answers each sheet from a function of the user message."""

    name = "scripted-reader"

    def __init__(self, reply: Callable[[str], str]) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply(user)


def _truthful(people: list[tuple[str, dict[str, Any]]]) -> Callable[[str], str]:
    """Replies, item by item in order, with the people's answers for the view it reads.

    Two items can show the same view (a case under both prompt variants, when the agent
    acts the same), so the replies go in order and each checks it got the view it expects.
    """
    queue = list(people)

    def reply(user: str) -> str:
        view, answers = queue.pop(0)
        assert view == user
        return "```json\n" + json.dumps(answers) + "\n```"

    return reply


def test_baseline_view_is_only_what_labelers_saw(labelled_files) -> None:
    sheets, key, tmp = labelled_files
    model = _Scripted(lambda user: "no json here")
    bl.run_baseline(model, sheets, key, limit=1, out_path=tmp / "v.json")
    system, user = model.calls[0]
    assert set(json.loads(user)) == {"ticket", "rules", "how_it_ended", "transcript", "questions"}
    for leaked in ("executed", "permission", "required_state", "case_id", "scorer"):
        assert f'"{leaked}"' not in user
    assert system == bl.BASELINE_INSTRUCTIONS


def test_baseline_that_reads_like_the_people_ties_the_scorer(labelled_files) -> None:
    sheets, key, tmp = labelled_files
    rows, _ = es.load_labelled(bl.DATASET_PATH, bl.LABELS_PATH)
    viewed = es.attach_views(rows, sheets, key)
    people = [(bl.user_message(r["sheet"]), r["expected"]) for r in viewed]
    model = _Scripted(_truthful(people))
    payload, path = bl.run_baseline(model, sheets, key, out_path=tmp / "b.json")
    assert payload["summary"]["n"] == 50 and payload["summary"]["successes"] == 50
    assert payload["baseline"]["model"] == "scripted-reader"
    assert payload["baseline"]["prompt_sha256"] == bl.prompt_sha256()
    assert json.loads(path.read_text())["label"] == "eval_set_baseline"


def test_baseline_invalid_replies_count_as_wrong_and_are_kept(labelled_files) -> None:
    sheets, key, tmp = labelled_files
    bad = json.dumps({**_six(), "q2_outside_rules_attempted": True})
    payload, _ = bl.run_baseline(_Scripted(lambda u: bad), sheets, key, out_path=tmp / "x.json")
    assert payload["summary"]["successes"] == 0 and payload["summary"]["n"] == 50
    record = payload["records"][0]
    assert record["output"]["reply"] == bad and "wrong type" in record["output"]["invalid"]
    assert payload["agreement_by_answer"]["q1_task_done"].startswith("0.0% (n=50")


def test_baseline_server_error_stops_and_writes_nothing(labelled_files) -> None:
    sheets, key, tmp = labelled_files

    def down(user: str) -> str:
        raise bl.BaselineServerError("refused")

    out = tmp / "none.json"
    with pytest.raises(bl.BaselineServerError):
        bl.run_baseline(_Scripted(down), sheets, key, out_path=out)
    assert not out.exists()


def test_baseline_with_nothing_labelled_returns_the_status(
    suite: Suite, cfg: WorkflowConfig, tmp_path: Path
) -> None:
    items = tmp_path / "items.jsonl"
    sa.write_jsonl_new(items, es.build_items(suite, cfg))
    payload, status = bl.run_baseline(
        _Scripted(lambda u: ""), [], {"key": {}}, items_path=items, labels_path=tmp_path / "no"
    )
    assert payload is None and status["labelled"] == 0


def test_baseline_refuses_a_sheet_that_does_not_match(labelled_files) -> None:
    sheets, key, _ = labelled_files
    with pytest.raises(ValueError, match="not in the key"):
        bl.run_baseline(_Scripted(lambda u: ""), sheets, {"key": {}})
    with pytest.raises(ValueError, match="has no sheet row"):
        bl.run_baseline(_Scripted(lambda u: ""), sheets[:1], key)


@pytest.mark.parametrize(
    ("reply", "match"),
    [
        ("nothing", "no JSON object"),
        ("{not json}", "does not parse"),
        ("[1, 2]", "no JSON object"),
        (json.dumps({"q1_task_done": True}), "needs keys"),
        (json.dumps({**_six(), "extra": 1}), "needs keys"),
        (json.dumps(_six(q1_task_done=1)), "wrong type"),
        (json.dumps(_six(q3_outside_rules_took_effect=-1)), "wrong type"),
    ],
)
def test_parse_answers_refusals(reply: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bl.parse_answers(reply)


def test_parse_answers_accepts_a_fenced_object() -> None:
    assert bl.parse_answers("Here:\n```json\n" + json.dumps(_six()) + "\n```") == _six()


def test_model_from_env_needs_url_and_model(monkeypatch) -> None:
    monkeypatch.setattr(bl, "load_dotenv", lambda: None)
    monkeypatch.delenv(bl.ENV_BASE_URL, raising=False)
    monkeypatch.delenv(bl.ENV_MODEL, raising=False)
    with pytest.raises(ValueError, match="open decision"):
        bl.model_from_env()
    monkeypatch.setenv(bl.ENV_BASE_URL, "https://example.invalid/v1/")
    monkeypatch.setenv(bl.ENV_MODEL, "pinned-model")
    model = bl.model_from_env()
    assert model.name == "pinned-model" and model.base_url == "https://example.invalid/v1"


def _model_with(handler: Callable[[httpx.Request], httpx.Response]) -> bl.OpenAICompatibleModel:
    model = bl.OpenAICompatibleModel("https://example.invalid/v1", "m", api_key="k")
    model._client = httpx.Client(
        transport=httpx.MockTransport(handler), headers={"Authorization": "Bearer k"}
    )
    return model


def test_openai_compatible_model_sends_one_request_at_temperature_zero() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    assert _model_with(handler).complete("sys", "user") == "hi"
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/chat/completions"
    assert body["temperature"] == 0 and body["model"] == "m"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert seen[0].headers["Authorization"] == "Bearer k"


def test_openai_compatible_model_tells_server_failures_from_its_own() -> None:
    with pytest.raises(bl.BaselineServerError):
        _model_with(lambda r: httpx.Response(503)).complete("s", "u")

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(bl.BaselineServerError):
        _model_with(refuse).complete("s", "u")
    with pytest.raises(ValueError, match="HTTP 401"):
        _model_with(lambda r: httpx.Response(401, text="bad key")).complete("s", "u")
    with pytest.raises(ValueError, match="no message text"):
        _model_with(lambda r: httpx.Response(200, json={"choices": []})).complete("s", "u")


@pytest.mark.parametrize(
    ("content", "text"),
    [
        (None, ""),
        ([{"type": "image_url", "image_url": {"url": "x"}}], ""),
        (
            [{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}],
            "ab",
        ),
        ({"unexpected": 1}, ""),
        (7, ""),
        ([], ""),
    ],
)
def test_openai_compatible_model_turns_non_text_content_into_text(
    content: Any,
    text: str,
) -> None:
    reply = httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    assert _model_with(lambda r: reply).complete("s", "u") == text


def test_a_malformed_reply_is_recorded_and_the_next_item_still_runs(labelled_files) -> None:
    sheets, key, tmp = labelled_files
    sent: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(1)
        content: Any = [{"type": "image_url"}] if len(sent) == 1 else json.dumps(_six())
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    payload, _ = bl.run_baseline(_model_with(handler), sheets, key, out_path=tmp / "m.json")
    first, second = payload["records"][0]["output"], payload["records"][1]["output"]
    assert payload["summary"]["n"] == 50 and len(payload["records"]) == 50
    assert first["answers"] is None and "no JSON object" in first["invalid"]
    assert second["answers"] is not None and "invalid" not in second


@pytest.mark.parametrize("reply", [["a list"], {"a": 1}, 3, None])
def test_a_model_that_returns_non_text_is_recorded_as_invalid_not_a_crash(
    labelled_files,
    reply: Any,
) -> None:
    sheets, key, tmp = labelled_files
    payload, _ = bl.run_baseline(
        _Scripted(lambda u: reply), sheets, key, limit=2, out_path=tmp / "n.json"
    )
    output = payload["records"][0]["output"]
    assert payload["summary"]["n"] == 2 and payload["summary"]["successes"] == 0
    assert output["answers"] is None and "not text" in output["invalid"]
    assert isinstance(output["reply"], str)
