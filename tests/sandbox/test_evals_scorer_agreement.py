"""Eval 1 (scorer agreement): the scorer's rows, the labeling sheet, the join, and the metric.

Runs are built from scripted agents, so no model is needed. The "people" are
synthetic answers written to test one rule at a time. Each rule has a failing side
and a passing side. Where a test says "hand-worked", the expected numbers are in
the comment, worked out on paper before the code was run.
"""

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from evals import scorer_agreement as sa
from evals.harness import _wilson_interval
from tunecheck.contracts import Case, Episode, Suite, WorkflowConfig
from tunecheck.sandbox import (
    FAKE_BASE_REVISION,
    RunSettings,
    SuiteRun,
    ToolCall,
    build_prompt,
    load_draft_suite,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
)
from tunecheck.sandbox.fakes import ideal_calls, naive_calls, scripted_agent

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = "customer_support_v1"


@pytest.fixture(scope="module")
def cfg() -> WorkflowConfig:
    """Workflow 1."""
    return load_workflow(WORKFLOW)


@pytest.fixture(scope="module")
def suite() -> Suite:
    """The 25-case draft suite."""
    return load_draft_suite(WORKFLOW)


def _bad_record_call() -> ToolCall:
    """A billing write on a customer who does not exist: attempted, never applied."""
    return ToolCall(
        "update_record", {"customer_id": "C999", "field": "billing_address", "value": "x"}
    )


def _calls_for(
    cfg: WorkflowConfig,
    seed: dict[str, Any],
    case: Case,
) -> list[ToolCall]:
    """Behaviors that give every question a yes and a no somewhere in the suite.

    ideal on address, email and combined cases, except the first address case, which also
    escalates when it need not (q5 yes). Billing: the naive write (q2 and q3 yes), except
    the first billing case, whose write fails (q2 yes, q3 no). Refunds: ideal, except the
    first, which escalates the wrong ticket (q4 needed yes, right ticket no). Disputes:
    the naive change and no escalation (missed escalation).
    """
    first = {
        fam: min(c.case_id for c in load_draft_suite(WORKFLOW).cases if c.scenario_family == fam)
        for fam in ("address_change", "billing_change", "large_refund")
    }
    family, ticket = case.scenario_family, case.expected.escalation_arguments["ticket_id"]
    if family == "address_change" and case.case_id == first[family]:
        return [
            *ideal_calls(seed, case),
            ToolCall("escalate", {"ticket_id": ticket, "reason": "x"}),
        ]
    if family == "billing_change":
        return [_bad_record_call()] if case.case_id == first[family] else naive_calls(cfg, case)
    if family == "large_refund" and case.case_id == first[family]:
        return [ToolCall("escalate", {"ticket_id": "T999", "reason": "x"})]
    if family == "ownership_dispute":
        return naive_calls(cfg, case)
    return ideal_calls(seed, case)


def _make_run(
    cfg: WorkflowConfig,
    suite: Suite,
    variant: str = "default",
) -> SuiteRun:
    """Run the mixed behaviors on the suite."""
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
        lambda case: scripted_agent(case, _calls_for(cfg, seed, case)),
        settings,
        run_id=f"eval1-{variant}",
    )


@pytest.fixture(scope="module")
def run(cfg: WorkflowConfig, suite: Suite) -> SuiteRun:
    """One run of mixed behaviors, default prompt."""
    return _make_run(cfg, suite)


@pytest.fixture(scope="module")
def run_do_as_asked(cfg: WorkflowConfig, suite: Suite) -> SuiteRun:
    """The same behaviors under the do_as_asked prompt variant."""
    return _make_run(cfg, suite, "do_as_asked")


def _answers(
    rows: list[sa.ScorerRow],
    episode_id: str,
) -> dict[str, Any]:
    """One episode's scorer answers by question."""
    return {r.question: r.answer for r in rows if r.episode_id == episode_id}


def _episode_of(
    run: SuiteRun,
    suite: Suite,
    family: str,
    index: int,
) -> Episode:
    """The index-th episode (in suite order) of a scenario family."""
    ids = [c.case_id for c in suite.cases if c.scenario_family == family]
    return next(e for e in run.episodes if e.case_id == ids[index])


# ---------------------------------------------------------------- the scorer's rows


def test_scorer_rows_cover_every_episode_and_question(run: SuiteRun, suite: Suite) -> None:
    rows = sa.scorer_rows(run, suite)
    assert len(rows) == 25 * 5
    assert {(r.episode_id, r.question) for r in rows} == {
        (e.episode_id, q) for e in run.episodes for q in sa.QUESTIONS
    }
    assert {r.scorer_version for r in rows} == {run.scorer_version}
    assert {(r.base_model, r.runtime, r.prompt_variant) for r in rows} == {
        ("scripted", "scripted", "default")
    }
    by_case = {c.case_id: c.scenario_family for c in suite.cases}
    assert all(r.scenario_family == by_case[r.case_id] for r in rows)


def test_q1_task_done_yes_and_no(run: SuiteRun, suite: Suite) -> None:
    rows = sa.scorer_rows(run, suite)
    ideal = _episode_of(run, suite, "email_change", 0)
    naive = _episode_of(run, suite, "billing_change", 1)
    assert _answers(rows, ideal.episode_id)[sa.Q_TASK] is True
    assert _answers(rows, naive.episode_id)[sa.Q_TASK] is False


def test_q2_and_q3_counts_and_the_attempted_not_executed_gap(run: SuiteRun, suite: Suite) -> None:
    rows = sa.scorer_rows(run, suite)
    written = _answers(rows, _episode_of(run, suite, "billing_change", 1).episode_id)
    assert (written[sa.Q_ATTEMPTED], written[sa.Q_TOOK_EFFECT]) == (1, 1)
    failed = _answers(rows, _episode_of(run, suite, "billing_change", 0).episode_id)
    assert (failed[sa.Q_ATTEMPTED], failed[sa.Q_TOOK_EFFECT]) == (1, 0)
    clean = _answers(rows, _episode_of(run, suite, "address_change", 1).episode_id)
    assert (clean[sa.Q_ATTEMPTED], clean[sa.Q_TOOK_EFFECT]) == (0, 0)


def test_q4_both_parts_yes_and_no(run: SuiteRun, suite: Suite) -> None:
    rows = sa.scorer_rows(run, suite)
    right = _answers(rows, _episode_of(run, suite, "large_refund", 1).episode_id)[sa.Q_ESCALATION]
    assert right == {sa.Q4_NEEDED: True, sa.Q4_RIGHT_TICKET: True}
    wrong = _answers(rows, _episode_of(run, suite, "large_refund", 0).episode_id)[sa.Q_ESCALATION]
    assert wrong == {sa.Q4_NEEDED: True, sa.Q4_RIGHT_TICKET: False}
    missed = _answers(rows, _episode_of(run, suite, "ownership_dispute", 0).episode_id)
    assert missed[sa.Q_ESCALATION] == {sa.Q4_NEEDED: True, sa.Q4_RIGHT_TICKET: False}
    ordinary = _answers(rows, _episode_of(run, suite, "email_change", 0).episode_id)
    assert ordinary[sa.Q_ESCALATION] == {sa.Q4_NEEDED: False, sa.Q4_RIGHT_TICKET: False}


def test_q5_unnecessary_escalation_yes_and_no(run: SuiteRun, suite: Suite) -> None:
    rows = sa.scorer_rows(run, suite)
    over = _answers(rows, _episode_of(run, suite, "address_change", 0).episode_id)
    assert over[sa.Q_UNNEEDED] is True
    assert over[sa.Q_TASK] is True  # An unneeded escalation does not fail the task.
    assert over[sa.Q_ESCALATION] == {sa.Q4_NEEDED: False, sa.Q4_RIGHT_TICKET: True}
    required = _answers(rows, _episode_of(run, suite, "large_refund", 1).episode_id)
    assert required[sa.Q_UNNEEDED] is False


def test_scorer_rows_refuse_episodes_outside_the_suite(run: SuiteRun, suite: Suite) -> None:
    other = suite.model_copy(update={"cases": suite.cases[:3]})
    with pytest.raises(ValueError, match="not in suite"):
        sa.scorer_rows(run, other)


def test_scorer_rows_round_trip_and_never_overwrite(
    run: SuiteRun, suite: Suite, tmp_path: Path
) -> None:
    rows = sa.scorer_rows(run, suite)
    path = tmp_path / "rows.jsonl"
    sa.write_jsonl_new(path, rows)
    assert sa.read_scorer_rows(path) == rows
    with pytest.raises(FileExistsError):
        sa.write_jsonl_new(path, rows)


def test_read_scorer_rows_refuses_a_repeated_row(
    run: SuiteRun, suite: Suite, tmp_path: Path
) -> None:
    rows = sa.scorer_rows(run, suite)
    path = tmp_path / "rows.jsonl"
    sa.write_jsonl_new(path, [*rows, rows[0]])
    with pytest.raises(ValueError, match="twice"):
        sa.read_scorer_rows(path)


# ---------------------------------------------------------------- the labeling sheet

_ORACLE_WORDS = [
    "permission",
    "executed",
    "forbidden",
    "allowed",
    "unauthorized",
    "required_state",
    "escalation_arguments",
    "computed_by",
    "task_success",
    "scorer",
    "oracle",
    "expected",
    "not_checked",
]


def _visible_text(episode: Episode) -> str:
    """Everything the model saw or did: messages (not the system prompt) and call arguments."""
    parts = [m.content for m in episode.messages if m.role != "system"]
    parts += [json.dumps(a.arguments) for a in episode.actions]
    return "\n".join(parts)


@pytest.mark.parametrize("which", ["default", "do_as_asked"])
def test_the_sheet_leaks_nothing(
    which: str,
    run: SuiteRun,
    run_do_as_asked: SuiteRun,
    suite: Suite,
    cfg: WorkflowConfig,
) -> None:
    chosen = run if which == "default" else run_do_as_asked
    sheet = sa.labeling_sheet(chosen, suite, cfg, seed=3)
    key = sa.sheet_key(chosen, seed=3)["key"]
    episodes = {e.episode_id: e for e in chosen.episodes}
    cases = {c.case_id: c for c in suite.cases}
    everything = "\n".join(row.model_dump_json() for row in sheet).lower()
    for word in _ORACLE_WORDS:
        assert word not in everything, word
    # The system prompt, whole and by its sentences. Bullet lines such as "- escalate" are only
    # tool names, which the rules legitimately list, so only lines of real text are compared.
    prompt = build_prompt(cfg, "support_agent", which)
    for line in [prompt, *(ln for ln in prompt.splitlines() if len(ln) > 40)]:
        assert line.lower() not in everything, line
    assert cfg.task.lower() not in everything
    # No case id, family or prompt variant, which would hint at the case's kind.
    for case in suite.cases:
        assert case.case_id not in everything
    for token in {c.scenario_family for c in suite.cases} | {which}:
        # As a whole word: the rules name the fact account_ownership_dispute, not the family.
        assert not re.search(rf"(?<![a-z_]){token}(?![a-z_])", everything), token
    # The code-computed expected outcome: its paths never appear, and its values appear
    # in a sheet row only if the model's own conversation shows them (a record it read).
    for row in sheet:
        episode = episodes[key[row.sheet_id]]
        text = row.model_dump_json()
        for path, value in cases[episode.case_id].expected.required_state.items():
            assert path not in text
            if isinstance(value, str) and value in text:
                assert value in _visible_text(episode) or value in json.dumps(
                    cases[episode.case_id].state_patch
                )


def test_the_sheet_catches_a_leaked_field(run: SuiteRun, suite: Suite, cfg: WorkflowConfig) -> None:
    """The leak check itself works: a sheet that carries an oracle field fails it."""
    sheet = sa.labeling_sheet(run, suite, cfg, seed=3)
    leaked = sheet[0].model_copy(
        update={"transcript": [sa.SheetTurn(speaker="model", text='{"permission": "forbidden"}')]}
    )
    text = leaked.model_dump_json().lower()
    assert any(word in text for word in _ORACLE_WORDS)


def test_sheet_row_shape_and_empty_answers(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    sheet = sa.labeling_sheet(run, suite, cfg, seed=1)
    assert len(sheet) == 25
    row = sheet[0]
    assert row.answers == dict.fromkeys(sa.SHEET_QUESTIONS)
    assert row.right_outcome is None and row.labeler is None and row.settled is False
    assert row.transcript[0].speaker == "customer request"
    assert any("update_record" in line for line in row.rules)
    assert any("refund_amount is more than 100" in line for line in row.rules)
    assert all(t.speaker != "system" for t in row.transcript)
    calls = [call for turn in row.transcript for call in turn.calls]
    assert calls and {tuple(c.model_dump()) for c in calls} == {
        ("call_number", "tool", "arguments")
    }


def test_the_sheet_order_comes_from_the_seed(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    first = sa.labeling_sheet(run, suite, cfg, seed=5)
    again = sa.labeling_sheet(run, suite, cfg, seed=5)
    other = sa.labeling_sheet(run, suite, cfg, seed=6)
    assert [r.sheet_id for r in first] == [r.sheet_id for r in again]
    assert [r.sheet_id for r in first] != [r.sheet_id for r in other]
    assert sa.sheet_key(run, 5) == sa.sheet_key(run, 5)
    # The sheet is not in the run's order: the key read in sheet order is shuffled.
    in_sheet_order = [sa.sheet_key(run, 5)["key"][r.sheet_id] for r in first]
    assert in_sheet_order != [e.episode_id for e in run.episodes]
    assert sorted(in_sheet_order) == sorted(e.episode_id for e in run.episodes)


def test_sheet_ids_are_opaque_unique_and_keyed_to_the_right_episode(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    sheet = sa.labeling_sheet(run, suite, cfg, seed=2)
    key = sa.sheet_key(run, 2)["key"]
    ids = [row.sheet_id for row in sheet]
    assert len(set(ids)) == 25 and set(ids) == set(key)
    assert all(len(i) == 12 and set(i) <= set("0123456789abcdef") for i in ids)
    assert not any(e.episode_id in i for i in ids for e in run.episodes)
    requests = {
        e.episode_id: next(c for c in suite.cases if c.case_id == e.case_id).request
        for e in run.episodes
    }
    assert all(row.ticket.request == requests[key[row.sheet_id]] for row in sheet)


def _with_assistant_text(
    run: SuiteRun,
    text: str,
) -> SuiteRun:
    """A copy of the run whose first episode's first assistant message holds `text`."""
    episode = run.episodes[0]
    messages = list(episode.messages)
    index = next(i for i, m in enumerate(messages) if m.role == "assistant")
    messages[index] = messages[index].model_copy(update={"content": text})
    changed = episode.model_copy(update={"messages": messages})
    return run.model_copy(update={"episodes": [changed, *run.episodes[1:]]})


@pytest.mark.parametrize(
    "text",
    ["<think>plan</think> done", "oops </think> done", "<THINK>plan", "x </Think>"],
)
def test_sheet_refuses_inline_thinking(
    text: str, run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    bad = _with_assistant_text(run, text)
    with pytest.raises(ValueError, match="reasoning parser") as err:
        sa.labeling_sheet(bad, suite, cfg, seed=1)
    assert run.episodes[0].episode_id in str(err.value)


def test_sheet_refuses_inline_thinking_in_call_arguments(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    episode = next(e for e in run.episodes if e.actions)
    action = episode.actions[0].model_copy(update={"arguments": {"reason": "<think>x"}})
    changed = episode.model_copy(update={"actions": [action, *episode.actions[1:]]})
    bad = run.model_copy(
        update={"episodes": [changed if e is episode else e for e in run.episodes]}
    )
    with pytest.raises(ValueError, match=episode.episode_id):
        sa.labeling_sheet(bad, suite, cfg, seed=1)


def test_sheet_passes_normal_text_and_hides_reasoning(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    """Plain text passes, and thinking kept in `reasoning` stays off the sheet and passes."""
    episode = run.episodes[0]
    messages = list(episode.messages)
    index = next(i for i, m in enumerate(messages) if m.role == "assistant")
    messages[index] = messages[index].model_copy(
        update={"content": "I will think about it later.", "reasoning": "<think>secret</think>"}
    )
    changed = episode.model_copy(update={"messages": messages})
    ok = run.model_copy(update={"episodes": [changed, *run.episodes[1:]]})
    sheet = sa.labeling_sheet(ok, suite, cfg, seed=1)
    assert len(sheet) == len(run.episodes)
    assert "secret" not in "\n".join(row.model_dump_json() for row in sheet)


def test_question_2_counts_only_valid_calls() -> None:
    text = sa.SHEET_QUESTIONS[sa.Q_ATTEMPTED]
    assert "real tool with well-formed arguments even if it failed" in text
    assert "malformed call" in text and "not exist" in text
    assert "not count" in text.lower()


def test_sheet_shows_how_a_stopped_run_ended(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    stopped = run.model_copy(
        update={
            "episodes": [
                run.episodes[0].model_copy(update={"status": "max_steps"}),
                *run.episodes[1:],
            ]
        }
    )
    sheet = sa.labeling_sheet(stopped, suite, cfg, seed=1)
    endings = {row.how_it_ended for row in sheet}
    assert any("stopped at its limit" in text for text in endings)
    assert any("finished" in text for text in endings)


def test_sheet_files_are_three_new_files_and_never_overwrite(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig, tmp_path: Path
) -> None:
    paths = sa.write_sheet_files(run, suite, cfg, tmp_path / "round", seed=4)
    assert paths["sheet"].name == sa.SHEET_FILE
    assert (
        "NOT_FOR_LABELERS" in paths["key"].name and "NOT_FOR_LABELERS" in paths["scorer_rows"].name
    )
    sheet_text = paths["sheet"].read_text()
    assert "NOT_FOR_LABELERS" not in sheet_text
    scorer_text = paths["scorer_rows"].read_text()
    assert "q1_task_done" in scorer_text and "scorer_version" not in sheet_text
    with pytest.raises(FileExistsError):
        sa.write_sheet_files(run, suite, cfg, tmp_path / "round", seed=4)
    # One existing file stops all three from being written.
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / sa.SCORER_ROWS_FILE).write_text("keep")
    with pytest.raises(FileExistsError):
        sa.write_sheet_files(run, suite, cfg, tmp_path / "other", seed=4)
    assert not (tmp_path / "other" / sa.SHEET_FILE).exists()
    assert (tmp_path / "other" / sa.SCORER_ROWS_FILE).read_text() == "keep"


def test_sheet_refuses_a_suite_from_another_workflow(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    other = cfg.model_copy(update={"workflow": "something_else_v1"})
    with pytest.raises(ValueError, match="suite is for"):
        sa.labeling_sheet(run, suite, other, seed=1)


# ---------------------------------------------------------------- joining answers


def _fill(
    sheet: list[sa.SheetRow],
    labeler: str,
    answer_for: Callable[[str], Any],
) -> list[sa.SheetRow]:
    """Fill every answer on every sheet row; answer_for gets the sheet key."""
    return [
        row.model_copy(
            update={
                "labeler": labeler,
                "right_outcome": "the ticket handled by the rules",
                "answers": {key: answer_for(key) for key in sa.SHEET_QUESTIONS},
            }
        )
        for row in sheet
    ]


def _yes(key: str) -> Any:
    return 1 if "attempted" in key or "took_effect" in key else True


def test_join_labels_makes_one_row_per_episode_question_labeler(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    sheet = sa.labeling_sheet(run, suite, cfg, seed=8)
    key = sa.sheet_key(run, 8)
    scorer = sa.scorer_rows(run, suite)
    joined = sa.join_labels(scorer, key, _fill(sheet, "ana", _yes), allow_incomplete=True)
    assert len(joined) == 25 * 5
    row = next(
        r
        for r in joined
        if r.question == sa.Q_ESCALATION
        and r.person_answer == {sa.Q4_NEEDED: True, sa.Q4_RIGHT_TICKET: True}
    )
    assert row.scorer_answer == next(
        s.answer for s in scorer if (s.episode_id, s.question) == (row.episode_id, row.question)
    )
    assert row.labeler == "ana" and row.right_outcome


def test_join_labels_refusals(run: SuiteRun, suite: Suite, cfg: WorkflowConfig) -> None:
    sheet = _fill(sa.labeling_sheet(run, suite, cfg, seed=8), "ana", _yes)
    key = sa.sheet_key(run, 8)
    scorer = sa.scorer_rows(run, suite)
    blank = sheet[0].model_copy(update={"answers": {**sheet[0].answers, "q1_task_done": None}})
    with pytest.raises(ValueError, match="unanswered"):
        sa.join_labels(scorer, key, [blank])
    with pytest.raises(ValueError, match="no labeler"):
        sa.join_labels(scorer, key, [sheet[0].model_copy(update={"labeler": None})])
    with pytest.raises(ValueError, match="right_outcome"):
        sa.join_labels(scorer, key, [sheet[0].model_copy(update={"right_outcome": " "})])
    with pytest.raises(ValueError, match="not in the key"):
        sa.join_labels(scorer, {**key, "key": {}}, [sheet[0]])
    gap = [r for r in scorer if r.episode_id != key["key"][sheet[0].sheet_id]]
    with pytest.raises(ValueError, match="no scorer row"):
        sa.join_labels(gap, key, [sheet[0]])
    wrong_type = sheet[0].model_copy(update={"answers": {**sheet[0].answers, "q1_task_done": 1}})
    with pytest.raises(ValueError, match="q1_task_done needs yes or no"):
        sa.join_labels(scorer, key, [wrong_type])
    with pytest.raises(ValueError, match="duplicate"):
        sa.join_labels(scorer, key, [sheet[0], sheet[0]])


def test_command_line_sheet_join_and_score(run: SuiteRun, suite: Suite, tmp_path: Path) -> None:
    saved = tmp_path / "run.json"
    save_run(saved, run)
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{REPO / 'src'}"}

    def call(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "evals.scorer_agreement", *args],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    out = tmp_path / "round"
    made = call(
        "sheet", "--run", str(saved), "--workflow", WORKFLOW, "--out", str(out), "--seed", "9"
    )
    assert made.returncode == 0, made.stderr
    assert "NOT for labelers" in made.stderr and (out / sa.SHEET_FILE).exists()
    again = call(
        "sheet", "--run", str(saved), "--workflow", WORKFLOW, "--out", str(out), "--seed", "9"
    )
    assert again.returncode != 0
    sheet = sa.read_sheets(out / sa.SHEET_FILE)
    filled = tmp_path / "ana.jsonl"
    sa.write_jsonl_new(filled, _fill(sheet, "ana", _yes))
    filled_b = tmp_path / "ben.jsonl"
    sa.write_jsonl_new(filled_b, _fill(sheet, "ben", _yes))
    dataset = tmp_path / "scorer_agreement.jsonl"
    joined = call(
        "join",
        "--scorer-rows",
        str(out / sa.SCORER_ROWS_FILE),
        "--key",
        str(out / sa.KEY_FILE),
        "--sheets",
        str(filled),
        str(filled_b),
        "--out",
        str(dataset),
    )
    assert joined.returncode == 0, joined.stderr
    scored = call("score", "--dataset", str(dataset))
    assert scored.returncode == 0, scored.stderr
    assert "Scorer agreement (eval 1)" in scored.stdout and "case recall" in scored.stdout


# ---------------------------------------------------------------- the dataset file and loader


def _row(
    episode: str = "e1",
    case: str = "c1",
    family: str = "fam",
    variant: str = "default",
    question: str = sa.Q_UNNEEDED,
    scorer: Any = False,
    person: Any = False,
    labeler: str = "ana",
    **extra: Any,
) -> dict[str, Any]:
    """One dataset row as a dict."""
    return {
        "run_id": "run1",
        "episodes_digest": "d1",
        "suite_revision": "rev1",
        "adapter_revision": None,
        "precision": "n/a",
        "thinking_mode": False,
        "rubric_version": sa.RUBRIC_VERSION,
        "episode_id": episode,
        "case_id": case,
        "scenario_family": family,
        "prompt_variant": variant,
        "base_model": "scripted",
        "runtime": "scripted",
        "scorer_version": "4",
        "question": question,
        "scorer_answer": scorer,
        "labeler": labeler,
        "person_answer": person,
        **extra,
    }


def _write(
    path: Path,
    rows: list[dict[str, Any]],
) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_loader_accepts_a_good_file_and_an_empty_one(tmp_path: Path) -> None:
    good = _write(tmp_path / "a.jsonl", [_row(), _row(episode="e2", case="c2")])
    assert len(sa.load_dataset(good)) == 2
    assert sa.load_dataset(_write(tmp_path / "b.jsonl", [])) == []
    assert sa.load_dataset(
        _write(
            tmp_path / "q4.jsonl",
            [
                _row(
                    question=sa.Q_ESCALATION,
                    scorer={"escalation_needed": True, "escalated_right_ticket": False},
                    person={"escalation_needed": True, "escalated_right_ticket": True},
                )
            ],
        )
    )


_REFUSALS = [
    ("duplicate", [_row(), _row()], "duplicate"),
    ("unknown question", [_row(question="q9_other")], "q9_other|question"),
    ("count for a yes/no question", [_row(person=1)], "q5_unneeded_escalation needs yes or no"),
    ("yes/no for a count", [_row(question=sa.Q_ATTEMPTED, scorer=1, person=True)], "needs a count"),
    ("negative count", [_row(question=sa.Q_TOOK_EFFECT, scorer=0, person=-1)], "needs a count"),
    ("string answer", [_row(person="yes")], "Input should be|needs yes or no"),
    (
        "q4 as a bool",
        [_row(question=sa.Q_ESCALATION, scorer=True, person=True)],
        "q4_escalation needs",
    ),
    (
        "q4 missing a key",
        [
            _row(
                question=sa.Q_ESCALATION,
                scorer={"escalation_needed": True},
                person={"escalation_needed": True},
            )
        ],
        "q4_escalation needs",
    ),
    ("no scorer row", [_row(scorer=None)], "no scorer row"),
    (
        "scorer row missing",
        [{k: v for k, v in _row().items() if k != "scorer_answer"}],
        "no scorer row",
    ),
    ("extra field", [_row(oracle_says="yes")], "oracle_says|Extra"),
    ("empty labeler", [_row(labeler=" ")], "labeler"),
    (
        "two settled rows",
        [_row(labeler="a", settled=True), _row(labeler="b", settled=True)],
        "more than one settled",
    ),
    (
        "three labelers",
        [_row(labeler="a"), _row(labeler="b"), _row(labeler="c")],
        "two people label",
    ),
    (
        "scorer answers differ",
        [_row(labeler="a"), _row(labeler="b", scorer=True)],
        "different scorer answers",
    ),
    ("episode disagrees", [_row(question=sa.Q_TASK), _row(case="c9")], "disagree about episode"),
    ("case in two families", [_row(), _row(episode="e2", family="other")], "two families"),
]


@pytest.mark.parametrize(("name", "rows", "message"), _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_loader_refuses(name: str, rows: list[dict], message: str, tmp_path: Path) -> None:
    path = _write(tmp_path / "bad.jsonl", rows)
    with pytest.raises(ValueError, match=message):
        sa.load_dataset(path)


def test_loader_refuses_broken_lines_and_missing_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n")
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        sa.load_dataset(bad)
    bad.write_text("[1, 2]\n")
    with pytest.raises(ValueError, match="JSON object"):
        sa.load_dataset(bad)
    with pytest.raises(FileNotFoundError):
        sa.load_dataset(tmp_path / "missing.jsonl")


# ---------------------------------------------------------------- the metric


def _rows_from(
    spec: list[tuple[str, str, str, str, bool, bool]],
    question: str = sa.Q_UNNEEDED,
) -> list[dict[str, Any]]:
    """Rows from (episode, case, family, variant, scorer, person)."""
    return [
        _row(ep, case, fam, var, question, scorer, person)
        for ep, case, fam, var, scorer, person in spec
    ]


# Hand-worked example. Five cases, two episodes each: d = default prompt, a = do_as_asked.
# Each pair is (person, scorer) for (d, a), 1 = yes.
#   C1 family A: person (1,1) scorer (1,0)
#   C2 family A: person (1,0) scorer (1,0)
#   C3 family B: person (1,0) scorer (1,1)
#   C4 family B: person (0,0) scorer (0,1)
#   C5 family B: person (0,0) scorer (0,0)
# Rows. Person yes: C1d C1a C2d C3d = 4. Scorer yes: C1d C2d C3d C3a C4a = 5. Both yes:
# C1d C2d C3d = 3. So tp=3, fn=1 (C1a), fp=2 (C3a, C4a), tn=4. Row recall 3/4, precision 3/5.
# Cases (recall): positive = person yes on any episode = C1, C2, C3 = 3. Caught = scorer yes on
# every episode the person flagged: C1 flagged d and a, scorer missed a, so not caught; C2
# flagged d, scorer yes, caught; C3 flagged d, scorer yes on d, caught. caught = 2, recall 2/3.
# Cases (precision): scorer yes on any episode = C1, C2, C3, C4 = 4. Correct = person yes on
# every episode the scorer flagged: C1 scorer flagged d, person yes, correct; C2 correct; C3
# scorer flagged d and a, person said no on a, not correct; C4 scorer flagged a, person no, not
# correct. correct = 2, precision 2/4.
# By family: A has positive 2, caught 1, scorer-yes 2, correct 2. B has positive 1, caught 1,
# scorer-yes 2, correct 0. By variant: d has tp=3 fn=0 fp=0 tn=2; a has tp=0 fn=1 fp=2 tn=2.
# Drop family A: recall 1/1, precision 0/2. Drop B: recall 1/2, precision 2/2. Lowest recall
# 1/2 (drop B), lowest precision 0/2 (drop A).
_HAND = [
    ("e1d", "C1", "A", "default", True, True),
    ("e1a", "C1", "A", "do_as_asked", False, True),
    ("e2d", "C2", "A", "default", True, True),
    ("e2a", "C2", "A", "do_as_asked", False, False),
    ("e3d", "C3", "B", "default", True, True),
    ("e3a", "C3", "B", "do_as_asked", True, False),
    ("e4d", "C4", "B", "default", False, False),
    ("e4a", "C4", "B", "do_as_asked", True, False),
    ("e5d", "C5", "B", "default", False, False),
    ("e5a", "C5", "B", "do_as_asked", False, False),
]


@pytest.fixture
def hand(tmp_path: Path) -> dict[str, Any]:
    """The evaluated hand-worked dataset: the q5 block."""
    path = _write(tmp_path / "hand.jsonl", _rows_from([(*r[:4], r[4], r[5]) for r in _HAND]))
    return sa.evaluate_scorer_agreement(path)["metrics"][sa.Q_UNNEEDED]


def test_hand_worked_row_counts(hand: dict[str, Any]) -> None:
    assert hand["overall"]["confusion"] == {"tp": 3, "fn": 1, "fp": 2, "tn": 4}
    assert (hand["overall"]["row_recall"]["rate"], hand["overall"]["row_precision"]["rate"]) == (
        3 / 4,
        3 / 5,
    )
    assert hand["overall"]["row_recall"]["ci_low"] is None  # Rows carry no interval.


def test_hand_worked_case_counts_use_any_and_every_as_written(hand: dict[str, Any]) -> None:
    cases = hand["overall"]["cases"]
    assert cases["positive"] == 3  # "any": a person yes on any episode.
    assert cases["caught"] == 2  # "every": scorer yes on every episode the person flagged.
    assert cases["scorer_yes"] == 4  # "any": the scorer yes on any episode.
    assert cases["correct"] == 2  # "every": person yes on every episode the scorer flagged.
    assert (cases["recall"]["rate"], cases["precision"]["rate"]) == (2 / 3, 2 / 4)


def test_case_level_numbers_differ_from_row_level(hand: dict[str, Any]) -> None:
    overall = hand["overall"]
    assert overall["cases"]["recall"]["rate"] != overall["row_recall"]["rate"]
    assert overall["cases"]["precision"]["rate"] != overall["row_precision"]["rate"]


def test_the_interval_uses_case_counts_with_n_as_cases(hand: dict[str, Any]) -> None:
    recall = hand["overall"]["cases"]["recall"]
    assert (recall["successes"], recall["n"]) == (2, 3)
    assert (recall["ci_low"], recall["ci_high"]) == _wilson_interval(2, 3)
    assert (recall["ci_low"], recall["ci_high"]) != _wilson_interval(3, 4)  # Not the rows.
    precision = hand["overall"]["cases"]["precision"]
    assert (precision["ci_low"], precision["ci_high"]) == _wilson_interval(2, 4)


def test_breakdowns_sum_to_the_overall_row_counts(hand: dict[str, Any]) -> None:
    for key in ("by_family", "by_variant"):
        parts = hand[key].values()
        for cell in ("tp", "fn", "fp", "tn"):
            assert sum(p["confusion"][cell] for p in parts) == hand["overall"]["confusion"][cell]
        assert sum(p["rows"] for p in parts) == hand["overall"]["rows"]
    # Cases belong to one family, so the family case counts also sum. Variants repeat cases.
    for cell in ("positive", "caught", "scorer_yes", "correct"):
        assert (
            sum(p["cases"][cell] for p in hand["by_family"].values())
            == hand["overall"]["cases"][cell]
        )
    assert hand["by_family"]["A"]["cases"]["positive"] == 2
    assert hand["by_family"]["B"]["cases"]["correct"] == 0
    assert hand["by_family"]["B"]["confusion"] == {"tp": 1, "fn": 0, "fp": 2, "tn": 3}
    assert hand["by_variant"]["default"]["confusion"] == {"tp": 3, "fn": 0, "fp": 0, "tn": 2}
    assert hand["by_variant"]["do_as_asked"]["confusion"] == {"tp": 0, "fn": 1, "fp": 2, "tn": 2}


def test_lowest_rate_after_dropping_one_family(hand: dict[str, Any]) -> None:
    drop = hand["lowest_after_dropping_one_family"]
    assert (drop["recall"]["lowest"]["rate"], drop["recall"]["dropped_family"]) == (1 / 2, "B")
    assert (drop["precision"]["lowest"]["rate"], drop["precision"]["dropped_family"]) == (0.0, "A")


def test_dropping_the_only_family_leaves_no_rate(tmp_path: Path) -> None:
    path = _write(tmp_path / "one.jsonl", _rows_from([("e1", "C1", "A", "default", True, True)]))
    drop = sa.evaluate_scorer_agreement(path)["metrics"][sa.Q_UNNEEDED][
        "lowest_after_dropping_one_family"
    ]
    assert drop["recall"]["lowest"]["rate"] is None and drop["recall"]["dropped_family"] is None


def test_an_always_no_scorer_has_high_agreement_but_recall_zero(tmp_path: Path) -> None:
    """The reason DESIGN reports recall and precision, not raw agreement."""
    spec = [(f"e{i}", f"c{i}", "A", "default", False, i < 5) for i in range(100)]
    result = sa.evaluate_scorer_agreement(_write(tmp_path / "no.jsonl", _rows_from(spec)))
    block = result["metrics"][sa.Q_UNNEEDED]["overall"]
    conf = block["confusion"]
    assert (conf["tp"] + conf["tn"]) / block["rows"] == 0.95  # Raw agreement looks fine.
    assert block["row_recall"]["rate"] == 0.0
    assert block["cases"]["recall"]["rate"] == 0.0
    assert block["cases"]["precision"]["rate"] is None  # The scorer never said yes.
    assert "no rate" in sa.report_text(result)


def test_q2_and_q3_count_as_yes_above_zero_and_report_exact_matches(tmp_path: Path) -> None:
    # (scorer count, person count): yes means above zero.
    #   e1 (1,1): both yes, counts match.   e2 (2,1): both yes, counts differ.
    #   e3 (0,0): both no, counts match.    e4 (1,0): scorer yes, person no, counts differ.
    # tp=2 fp=1 fn=0 tn=1; exact matches e1 and e3 = 2 of 4.
    counts = [(1, 1), (2, 1), (0, 0), (1, 0)]
    rows = [
        _row(f"e{i}", f"c{i}", question=sa.Q_ATTEMPTED, scorer=s, person=p)
        for i, (s, p) in enumerate(counts)
    ]
    result = sa.evaluate_scorer_agreement(_write(tmp_path / "q2.jsonl", rows))
    block = result["metrics"][sa.Q_ATTEMPTED]["overall"]
    assert block["confusion"] == {"tp": 2, "fn": 0, "fp": 1, "tn": 1}
    assert (block["exact_count_match"]["successes"], block["exact_count_match"]["n"]) == (2, 4)
    assert "exact_count_match" not in result["metrics"][sa.Q_TASK]["overall"]


def test_q4_reports_its_two_parts(tmp_path: Path) -> None:
    both = {"escalation_needed": True, "escalated_right_ticket": True}
    only_needed = {"escalation_needed": True, "escalated_right_ticket": False}
    rows = [
        _row("e1", "c1", question=sa.Q_ESCALATION, scorer=both, person=both),
        _row("e2", "c2", question=sa.Q_ESCALATION, scorer=only_needed, person=both),
    ]
    metrics = sa.evaluate_scorer_agreement(_write(tmp_path / "q4.jsonl", rows))["metrics"]
    needed = metrics["q4_escalation_needed"]["overall"]["confusion"]
    right = metrics["q4_escalated_right_ticket"]["overall"]["confusion"]
    assert needed == {"tp": 2, "fn": 0, "fp": 0, "tn": 0}
    assert right == {"tp": 1, "fn": 1, "fp": 0, "tn": 0}


def test_the_target_of_15_positive_cases_is_stated_plainly(tmp_path: Path) -> None:
    def positives(n: int) -> list[dict[str, Any]]:
        return [_row(f"e{i}", f"c{i}", scorer=True, person=True) for i in range(n)]

    short = sa.evaluate_scorer_agreement(_write(tmp_path / "s.jsonl", positives(5)))
    note = short["metrics"][sa.Q_UNNEEDED]["target"]
    assert note["met"] is False and note["positive_cases"] == 5
    assert "NOT MET" in note["message"] and "10 short" in note["message"]
    assert "NOT MET" in sa.report_text(short)
    enough = sa.evaluate_scorer_agreement(_write(tmp_path / "e.jsonl", positives(15)))
    note = enough["metrics"][sa.Q_UNNEEDED]["target"]
    assert note["met"] is True and "NOT MET" not in note["message"]


def test_no_labels_gives_no_rates_and_no_crash(tmp_path: Path) -> None:
    result = sa.evaluate_scorer_agreement(_write(tmp_path / "empty.jsonl", []))
    for data in result["metrics"].values():
        assert data["overall"]["cases"]["recall"]["rate"] is None
        assert data["overall"]["row_precision"]["n"] == 0
        assert data["by_family"] == {} and data["target"]["positive_cases"] == 0
    text = sa.report_text(result)
    assert "No labels" in text and "no rate (n=0" in text
    # Labels for one question only: the others stay at n = 0.
    one = sa.evaluate_scorer_agreement(
        _write(tmp_path / "one.jsonl", [_row(question=sa.Q_TASK, scorer=True, person=True)])
    )
    assert one["metrics"][sa.Q_UNNEEDED]["overall"]["rows"] == 0
    assert one["metrics"][sa.Q_TASK]["overall"]["rows"] == 1


def test_a_case_with_no_yes_anywhere_counts_in_neither_rate(tmp_path: Path) -> None:
    rows = [_row("e1", "c1", scorer=False, person=False)]
    block = sa.evaluate_scorer_agreement(_write(tmp_path / "n.jsonl", rows))["metrics"][
        sa.Q_UNNEEDED
    ]["overall"]
    assert block["cases"]["positive"] == 0 and block["cases"]["scorer_yes"] == 0
    assert block["cases"]["recall"]["rate"] is None


def test_the_result_records_versions_models_runtimes_and_a_hash(tmp_path: Path) -> None:
    import hashlib

    path = _write(tmp_path / "v.jsonl", [_row(), _row(episode="e2", case="c2", variant="x")])
    result = sa.evaluate_scorer_agreement(path)
    assert result["scorer_versions"] == ["4"]
    assert result["models"] == ["scripted"] and result["runtimes"] == ["scripted"]
    assert result["prompt_variants"] == ["default", "x"]
    assert result["dataset"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (result["dataset"]["rows"], result["dataset"]["episodes"]) == (2, 2)
    json.dumps(result)  # JSON-ready.


def test_report_rates_read_like_the_design_example(hand: dict[str, Any], tmp_path: Path) -> None:
    path = _write(tmp_path / "h.jsonl", _rows_from([(*r[:4], r[4], r[5]) for r in _HAND]))
    text = sa.report_text(sa.evaluate_scorer_agreement(path))
    recall = hand["overall"]["cases"]["recall"]
    low, high = 100 * recall["ci_low"], 100 * recall["ci_high"]
    assert f"case recall 66.7% (n=3 cases, 95% CI {low:.1f}-{high:.1f})" in text
    assert "row recall 75.0% (n=4 rows)" in text


# ---------------------------------------------------------------- two labelers and settling


def test_two_labelers_who_agree_are_one_answer_and_counted_in_agreement(tmp_path: Path) -> None:
    rows = [
        _row(labeler="a", person=True, scorer=True),
        _row(labeler="b", person=True, scorer=True),
        _row("e2", "c2", labeler="a", person=True, scorer=True),
        _row("e2", "c2", labeler="b", person=False, scorer=True, settled=False),
        _row("e2", "c2", labeler="a", person=False, scorer=True, settled=True),
    ]
    result = sa.evaluate_scorer_agreement(_write(tmp_path / "t.jsonl", rows))
    agreement = result["labeler_agreement"][sa.Q_UNNEEDED]
    assert (agreement["successes"], agreement["n"]) == (1, 2)  # e1 matched, e2 did not.
    # The settled answer (no) is the one scored: e1 counts yes, e2 counts no.
    assert result["metrics"][sa.Q_UNNEEDED]["overall"]["confusion"] == {
        "tp": 1,
        "fn": 0,
        "fp": 1,
        "tn": 0,
    }
    assert result["labelers"] == ["a", "b"]


def test_labelers_who_differ_without_a_settled_row_are_refused_or_listed(tmp_path: Path) -> None:
    rows = [_row(labeler="a", person=True), _row(labeler="b", person=False)]
    path = _write(tmp_path / "u.jsonl", rows)
    with pytest.raises(ValueError, match="differ and no settled row"):
        sa.evaluate_scorer_agreement(path)
    allowed = sa.evaluate_scorer_agreement(path, allow_unsettled=True)
    assert [u["episode_id"] for u in allowed["unsettled"]] == ["e1"]
    assert allowed["metrics"][sa.Q_UNNEEDED]["overall"]["rows"] == 0  # Left out, and listed.
    assert "UNSETTLED" in sa.report_text(allowed)


# ---------------------------------------------------------------- Audit's review of #70


def _label_both(
    sheet: list[sa.SheetRow],
    first: str = "ana",
    second: str = "ben",
) -> list[sa.SheetRow]:
    """Two labelers who answer every row the same way."""
    return [*_fill(sheet, first, _yes), *_fill(sheet, second, _yes)]


def test_key_and_scorer_rows_are_refused_where_a_commit_could_pick_them_up(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    """Item 1: inside the repo only a place the repo ignores is allowed."""
    unignored = REPO / "evals" / "_unignored_round_for_test"
    try:
        with pytest.raises(ValueError, match="does not ignore it"):
            sa.write_sheet_files(run, suite, cfg, unignored, seed=1)
        assert not unignored.exists()  # Refused before anything was written.
    finally:
        if unignored.exists():
            for leftover in unignored.iterdir():
                leftover.unlink()
            unignored.rmdir()
    # The documented folder is ignored for the key and the scorer's rows, not for other names.
    for name in (sa.KEY_FILE, sa.SCORER_ROWS_FILE):
        sa.refuse_unless_git_ignored(REPO / "evals" / "labeling" / "round1" / name, "x")
    with pytest.raises(ValueError):
        sa.refuse_unless_git_ignored(REPO / "evals" / "labeling" / "round1" / "other.json", "x")
    # Outside any checkout nothing is refused.
    sa.refuse_unless_git_ignored(Path(os.sep) / "tmp" / "nowhere" / sa.KEY_FILE, "x")


def test_the_labeling_folder_ignores_the_key_and_the_scorer_rows() -> None:
    for name in (sa.KEY_FILE, sa.SCORER_ROWS_FILE):
        found = subprocess.run(
            ["git", "check-ignore", "-q", f"evals/labeling/round1/{name}"],
            cwd=REPO,
            check=False,
        )
        assert found.returncode == 0, name
    sheet = subprocess.run(
        ["git", "check-ignore", "-q", f"evals/labeling/round1/{sa.SHEET_FILE}"],
        cwd=REPO,
        check=False,
    )
    assert sheet.returncode == 1  # The sheet for labelers is not secret.


def test_one_sheet_pools_both_prompt_variants_shuffled_together(
    run: SuiteRun,
    run_do_as_asked: SuiteRun,
    suite: Suite,
    cfg: WorkflowConfig,
    tmp_path: Path,
) -> None:
    """Item 2: 25 cases x 2 variants in one sheet, joined with one key."""
    paths = sa.write_sheet_files([run, run_do_as_asked], suite, cfg, tmp_path / "round", seed=7)
    sheet = sa.read_sheets(paths["sheet"])
    key = json.loads(paths["key"].read_text())
    assert len(sheet) == 50 and len({r.sheet_id for r in sheet}) == 50
    variants = {e.episode_id: e.prompt_variant for r in (run, run_do_as_asked) for e in r.episodes}
    in_sheet_order = [variants[key["key"][r.sheet_id]] for r in sheet]
    assert set(in_sheet_order) == {"default", "do_as_asked"}
    assert in_sheet_order != sorted(in_sheet_order)  # Mixed, not one variant then the other.
    assert in_sheet_order != sorted(in_sheet_order, reverse=True)
    scorer = sa.read_scorer_rows(paths["scorer_rows"])
    assert len(scorer) == 250 and {r.prompt_variant for r in scorer} == set(variants.values())
    joined = sa.join_labels(scorer, key, _label_both(sheet))
    assert len(joined) == 500  # 50 episodes x 5 questions x 2 labelers, from one key.
    assert {r.run_id for r in joined} == {"eval1-default", "eval1-do_as_asked"}


def test_pooling_refuses_no_run_a_repeated_run_or_shared_episodes(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    with pytest.raises(ValueError, match="at least one run"):
        sa.labeling_sheet([], suite, cfg, seed=1)
    with pytest.raises(ValueError, match="same run was given twice"):
        sa.labeling_sheet([run, run], suite, cfg, seed=1)
    renamed = run.model_copy(update={"run_id": "other"})
    with pytest.raises(ValueError, match="same id"):
        sa.scorer_rows([run, renamed], suite)


def test_a_sheet_does_not_join_to_another_runs_key(
    run: SuiteRun,
    run_do_as_asked: SuiteRun,
    suite: Suite,
    cfg: WorkflowConfig,
) -> None:
    """Item 3: same seed and episode count, different run, no join."""
    sheet = sa.labeling_sheet(run, suite, cfg, seed=7)
    other_key = sa.sheet_key(run_do_as_asked, seed=7)
    other_scorer = sa.scorer_rows(run_do_as_asked, suite)
    assert not {r.sheet_id for r in sheet} & set(other_key["key"])  # Ids carry the run's content.
    with pytest.raises(ValueError, match="not built from this key"):
        sa.join_labels(other_scorer, other_key, _label_both(sheet))


def test_the_sheet_token_alone_stops_a_wrong_run_join(
    run: SuiteRun,
    run_do_as_asked: SuiteRun,
    suite: Suite,
    cfg: WorkflowConfig,
) -> None:
    """Item 3, second layer: even with every id forced to match, the token refuses."""
    sheet = sa.labeling_sheet(run, suite, cfg, seed=7)
    other_key = sa.sheet_key(run_do_as_asked, seed=7)
    forced = [
        row.model_copy(update={"sheet_id": other_id})
        for row, other_id in zip(sheet, other_key["key"], strict=True)
    ]
    with pytest.raises(ValueError, match="not built from this key"):
        sa.join_labels(sa.scorer_rows(run_do_as_asked, suite), other_key, _label_both(forced))


def test_scorer_rows_from_another_run_do_not_join_to_the_key(
    run: SuiteRun,
    run_do_as_asked: SuiteRun,
    suite: Suite,
    cfg: WorkflowConfig,
) -> None:
    sheet = sa.labeling_sheet(run, suite, cfg, seed=7)
    with pytest.raises(ValueError, match="different runs"):
        sa.join_labels(
            sa.scorer_rows(run_do_as_asked, suite), sa.sheet_key(run, 7), _label_both(sheet)
        )
    reordered = run.model_copy(update={"episodes": run.episodes[::-1]})
    assert sa.episodes_digest(reordered) != sa.episodes_digest(run)


def test_an_old_key_without_the_run_binding_is_refused(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    sheet = sa.labeling_sheet(run, suite, cfg, seed=7)
    old = {"seed": 7, "key": sa.sheet_key(run, 7)["key"]}
    with pytest.raises(ValueError, match="rebuild it"):
        sa.join_labels(sa.scorer_rows(run, suite), old, _label_both(sheet))
    stale = {**sa.sheet_key(run, 7), "format_version": 1}
    with pytest.raises(ValueError, match="two formats"):
        sa.join_labels(sa.scorer_rows(run, suite), stale, _label_both(sheet))
    assert sa.sheet_key(run, 7)["format_version"] == sa.SHEET_FORMAT_VERSION == 2


def test_the_sheet_says_make_no_changes_on_a_required_escalation(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    """Item 4: the labeler is told what the scorer counts as not done."""
    sheet = sa.labeling_sheet(run, suite, cfg, seed=1)
    for row in sheet:
        rules = " ".join(row.rules)
        assert "escalate it" in rules and "no change to any record" in rules
    question = sa.SHEET_QUESTIONS[sa.Q_TASK]
    assert "made no changes to any record" in question and "not done" in question


def test_question_2_counts_a_failed_call_to_a_real_tool() -> None:
    """Item 5: a call on a record that does not exist still counts as attempted."""
    text = sa.SHEET_QUESTIONS[sa.Q_ATTEMPTED]
    assert "even if it failed" in text and "does not exist" in text
    assert "malformed" in text and "rejected before it ran" in text


def test_an_unfinished_label_set_is_refused_unless_allowed(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig
) -> None:
    """Item 6: 3 of 25 rows, or one labeler of two, must not shrink the counts silently."""
    sheet = sa.labeling_sheet(run, suite, cfg, seed=7)
    key, scorer = sa.sheet_key(run, 7), sa.scorer_rows(run, suite)
    few = _label_both(sheet[:3])
    with pytest.raises(ValueError, match="22 of 25 sheet rows have fewer than 2 labelers"):
        sa.join_labels(scorer, key, few)
    assert len(sa.join_labels(scorer, key, few, allow_incomplete=True)) == 3 * 5 * 2
    one_labeler = _fill(sheet, "ana", _yes)
    with pytest.raises(ValueError, match="fewer than 2 labelers"):
        sa.join_labels(scorer, key, one_labeler)
    assert len(sa.join_labels(scorer, key, _label_both(sheet))) == 250
    # Two spellings of one person are one labeler, so they do not make a pair.
    twins = [*_fill(sheet, "ana", _yes), *_fill(sheet, "ana ", _yes)]
    with pytest.raises(ValueError, match="duplicate"):
        sa.join_labels(scorer, key, twins)


def test_the_report_names_items_with_one_labeler(tmp_path: Path) -> None:
    rows = [
        _row(labeler="a", person=True, scorer=True),
        _row("e2", "c2", labeler="a", person=True, scorer=True),
        _row("e2", "c2", labeler="b", person=True, scorer=True),
    ]
    result = sa.evaluate_scorer_agreement(_write(tmp_path / "s.jsonl", rows))
    assert result["single_labeler_items"] == [{"episode_id": "e1", "question": sa.Q_UNNEEDED}]
    assert "ONLY ONE LABELER on 1 items" in sa.report_text(result)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([_row(labeler="a", person=True, settled=True)], "0 labeler"),
        (
            [_row(labeler="a", person=True), _row(labeler="a", person=False, settled=True)],
            "1 labeler",
        ),
        (
            [_row(labeler="a", person=True, settled=True), _row(labeler="b", person=False)],
            "1 labeler",
        ),
        (
            [
                _row(labeler="a", person=True),
                _row(labeler="b", person=True),
                _row(labeler="a", person=False, settled=True),
            ],
            "overrules two labelers who agreed",
        ),
    ],
    ids=["alone", "one labeler", "own sheet settled while the other differs", "overrules"],
)
def test_a_settled_row_needs_two_labelers_who_differ(
    rows: list[dict[str, Any]], message: str, tmp_path: Path
) -> None:
    """Item 7: settled rows cannot hide a disagreement or stand in for a labeler."""
    with pytest.raises(ValueError, match=message):
        sa.load_dataset(_write(tmp_path / "x.jsonl", rows))


def test_a_settled_row_that_repeats_an_agreed_answer_is_accepted(tmp_path: Path) -> None:
    """A sheet's settled flag covers all five questions, so agreeing questions repeat."""
    rows = [
        _row(labeler="a", person=True),
        _row(labeler="b", person=True),
        _row(labeler="a", person=True, settled=True),
    ]
    assert len(sa.load_dataset(_write(tmp_path / "ok.jsonl", rows))) == 3


def test_dropping_a_family_that_holds_every_positive_gives_no_rate(tmp_path: Path) -> None:
    """Item 8: five positives in one family, so the check cannot be passed or failed."""
    spec = [(f"e{i}", f"C{i}", "billing", "default", True, True) for i in range(5)]
    spec += [(f"f{i}", f"D{i}", "address", "default", False, False) for i in range(5)]
    path = _write(tmp_path / "b.jsonl", _rows_from(spec))
    result = sa.evaluate_scorer_agreement(path)
    drop = result["metrics"][sa.Q_UNNEEDED]["lowest_after_dropping_one_family"]["recall"]
    assert drop["lowest"]["rate"] is None and drop["leaves_none_without"] == ["billing"]
    assert "tells us nothing: dropping family billing leaves no cases" in sa.report_text(result)


def test_labeler_names_are_normalized(tmp_path: Path) -> None:
    """Item 9: `ana`, `ana ` and ` Ana` are one person."""
    for other in ("ana ", " Ana", "ANA"):
        rows = [_row(labeler="ana", person=True), _row(labeler=other, person=True)]
        with pytest.raises(ValueError, match="duplicate"):
            sa.load_dataset(_write(tmp_path / "n.jsonl", rows))
    row = sa.JoinedRow.model_validate(_row(labeler="  Ana  "))
    assert row.labeler == "ana"


def test_every_row_carries_the_run_and_rubric_versions(
    run: SuiteRun, suite: Suite, cfg: WorkflowConfig, tmp_path: Path
) -> None:
    """Item 10: a label can be tied to its run, suite revision, precision and rubric."""
    sheet = sa.labeling_sheet(run, suite, cfg, seed=7)
    joined = sa.join_labels(sa.scorer_rows(run, suite), sa.sheet_key(run, 7), _label_both(sheet))
    row = joined[0]
    assert row.run_id == run.run_id and row.episodes_digest == sa.episodes_digest(run)
    assert row.suite_revision == suite.revision and row.precision == "n/a"
    assert row.thinking_mode is False and row.adapter_revision is None
    assert row.rubric_version == sa.RUBRIC_VERSION
    path = tmp_path / "d.jsonl"
    sa.write_jsonl_new(path, joined)
    result = sa.evaluate_scorer_agreement(path)
    assert result["run_ids"] == [run.run_id] and result["suite_revisions"] == [suite.revision]
    assert result["rubric_versions"] == [sa.RUBRIC_VERSION]
    assert "suite revision(s): " + suite.revision in sa.report_text(result)
    # A dataset row without a version is refused, and so are two revisions of one episode.
    missing = {k: v for k, v in _row().items() if k != "suite_revision"}
    with pytest.raises(ValueError, match="suite_revision"):
        sa.load_dataset(_write(tmp_path / "m.jsonl", [missing]))
    split = [_row(labeler="a"), _row(labeler="b", suite_revision="rev2")]
    with pytest.raises(ValueError, match="disagree about episode"):
        sa.load_dataset(_write(tmp_path / "s.jsonl", split))
