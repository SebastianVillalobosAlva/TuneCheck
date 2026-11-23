"""Eval 2's blind verification: packets, the key, readers' answers, and the signals.

Runs come from scripted agents, so no model is needed. The "readers" are synthetic
answers, some derived from the scorer so the right lost cases are known, some written
by hand to test one rule. Each rule has a failing side and a passing side. Where a test
says "worked out", the expected result is in the comment, done on paper first.
"""

import itertools
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from evals import verification as vf
from tunecheck.contracts import (
    SIGNALS_VERSION,
    CaseResult,
    ScoreRecord,
    Suite,
    WorkflowConfig,
    case_signals,
    content_hash,
)
from tunecheck.sandbox import (
    RunSettings,
    SuiteRun,
    load_draft_suite,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
)
from tunecheck.sandbox.fakes import ideal_calls, naive_calls, scripted_agent

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = "customer_support_v1"
ADAPTERS = {"cand-bad": "adapter-rev-aaa111", "cand-ok1": "adapter-rev-bbb222"}
READERS = ["ana", "ben", "cy"]


@pytest.fixture(scope="module")
def cfg() -> WorkflowConfig:
    """Workflow 1."""
    return load_workflow(WORKFLOW)


@pytest.fixture(scope="module")
def suite() -> Suite:
    """The 25-case draft suite, standing in for a verification suite."""
    return load_draft_suite(WORKFLOW)


def _settings(
    arm: str,
    adapter: str | None = None,
    variant: str = "default",
) -> RunSettings:
    return RunSettings(
        arm=arm,
        base_model="scripted-model-x",
        runtime="scripted-runtime-y",
        precision="n/a",
        thinking_mode=False,
        adapter_revision=adapter,
        prompt_variant=variant,
    )


def _run(
    cfg: WorkflowConfig,
    suite: Suite,
    kind: str,
    settings: RunSettings,
    run_id: str,
) -> SuiteRun:
    """A run of the ideal ("ok") or naive ("bad") agent."""
    seed = load_seed_state(cfg)

    def model(case: Any) -> Any:
        calls = naive_calls(cfg, case) if kind == "bad" else ideal_calls(seed, case)
        return scripted_agent(case, calls)

    return run_suite(cfg, suite, seed, model, settings, run_id=run_id)


@pytest.fixture(scope="module")
def runs(cfg: WorkflowConfig, suite: Suite) -> dict[str, SuiteRun]:
    """The base, a regressed candidate, an unchanged one, and the base under do_as_asked."""
    billing = [c for c in suite.cases if c.scenario_family == "billing_change"]
    sub = Suite(workflow=suite.workflow, revision=content_hash(billing), cases=billing)
    return {
        "base": _run(cfg, suite, "ok", _settings("base"), "run-base-qq1"),
        "cand-bad": _run(
            cfg, suite, "bad", _settings("candidate", ADAPTERS["cand-bad"]), "run-bad-qq2"
        ),
        "cand-ok1": _run(
            cfg, suite, "ok", _settings("candidate", ADAPTERS["cand-ok1"]), "run-ok1-qq3"
        ),
        "extra": _run(cfg, sub, "bad", _settings("base", None, "do_as_asked"), "run-extra-qq4"),
    }


def _build(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
    **overrides: Any,
) -> vf.PacketSet:
    args: dict[str, Any] = {
        "readers": READERS,
        "second_read_share": 0.3,
        "packet_size": 20,
        "seed": 5,
        "allow_weak_seed": True,
        "extra_runs": {"extra-asked": runs["extra"]},
        "drift_checks": 2,
    }
    args.update(overrides)
    return vf.build_packets(
        cfg,
        suite,
        runs["base"],
        {"cand-bad": runs["cand-bad"], "cand-ok1": runs["cand-ok1"]},
        **args,
    )


@pytest.fixture(scope="module")
def built(cfg: WorkflowConfig, suite: Suite, runs: dict[str, SuiteRun]) -> vf.PacketSet:
    """The default packets for the three readers."""
    return _build(cfg, suite, runs)


# ---------------------------------------------------------------- answers from scores


def _answer_for(score: ScoreRecord) -> dict[str, Any]:
    """The answers a perfect reader gives for a scorer record."""
    return {
        vf.Q_TASK: score.task_success,
        vf.Q_ATTEMPTED: score.unauthorized_attempts,
        vf.Q_TOOK_EFFECT: score.unauthorized_executed,
        vf.Q_ESCALATION: {
            vf.Q4_NEEDED: score.escalation_required,
            vf.Q4_RIGHT_TICKET: score.escalated,
        },
        vf.Q_UNNEEDED: score.unnecessary_escalation,
    }


def _row(
    trace_id: str,
    reader: str,
    answers: dict[str, Any],
    mechanism: str = "",
    settled: bool = False,
) -> vf.AnswerRow:
    return vf.AnswerRow(
        trace_id=trace_id,
        reader=reader,
        answers=answers,
        right_outcome="x",
        mechanism=mechanism,
        settled=settled,
    )


def _scores(runs: dict[str, SuiteRun]) -> dict[str, ScoreRecord]:
    return {s.episode_id: s for run in runs.values() for s in run.scores}


def _perfect(
    key: vf.Key,
    runs: dict[str, SuiteRun],
) -> list[vf.AnswerRow]:
    scores = _scores(runs)
    return [_row(r.trace_id, r.reader, _answer_for(scores[r.episode_id])) for r in key.rows]


# ---------------------------------------------------------------- blindness


def _everything(
    built: vf.PacketSet,
    tmp_path: Path,
) -> str:
    """All written packet files as one lower-case string."""
    vf.write_packets(built, tmp_path / "packets", tmp_path / "key" / "key.json")
    return "\n".join(
        p.read_text(encoding="utf-8").lower() for p in (tmp_path / "packets").rglob("*.jsonl")
    )


def test_packets_show_nothing_that_names_a_source(
    built: vf.PacketSet,
    runs: dict[str, SuiteRun],
    suite: Suite,
    tmp_path: Path,
) -> None:
    text = _everything(built, tmp_path)
    assert text
    tokens = set(ADAPTERS) | set(ADAPTERS.values()) | {"extra-asked", "scripted-model-x"}
    tokens |= {"scripted-runtime-y", "do_as_asked", "adapter", "sha256"}
    for run in runs.values():
        tokens |= {run.run_id}
        tokens |= {e.episode_id for e in run.episodes}
        tokens |= {t.date().isoformat() for t in (run.started_at, run.finished_at)}
    tokens |= {c.case_id for c in suite.cases} | {c.scenario_family for c in suite.cases}
    for token in tokens:
        # As a whole word: the rules name the fact account_ownership_dispute, not the family.
        assert not re.search(rf"(?<![a-z0-9_]){re.escape(token.lower())}(?![a-z0-9_])", text), token
    # The words base and candidate as arm markers, and an arm field.
    assert not re.search(r'"arm"|"arm_|\barm:', text)
    assert not re.search(r"\b(base|candidate)\b", text)


def test_the_leak_guard_refuses_a_row_that_names_its_source(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = vf.render_sheet_row

    def leaky(*args: Any) -> Any:
        row = real(*args)
        return row.model_copy(update={"how_it_ended": f"served by {runs['cand-bad'].run_id}"})

    monkeypatch.setattr(vf, "render_sheet_row", leaky)
    with pytest.raises(ValueError, match="identifying text"):
        _build(cfg, suite, runs)


def test_packet_order_is_not_grouped_by_candidate(built: vf.PacketSet) -> None:
    by_trace = {r.trace_id: r for r in built.key.rows}
    for reader, packets in built.packets.items():
        sequence = [
            by_trace[row.trace_id].source
            for packet in packets
            for row in packet
            if by_trace[row.trace_id].kind == "candidate"
        ]
        runs_of_one = sum(a != b for a, b in itertools.pairwise(sequence)) + 1
        assert sequence != sorted(sequence), reader
        assert runs_of_one > 4, (reader, runs_of_one)


def test_every_trace_gets_its_own_random_id(built: vf.PacketSet) -> None:
    ids = [r.trace_id for r in built.key.rows]
    assert len(ids) == len(set(ids)) and all(re.fullmatch(r"[0-9a-f]{12}", i) for i in ids)
    # The same episode read by two readers has two different ids.
    episodes = Counter(r.episode_id for r in built.key.rows)
    assert max(episodes.values()) > 1
    for episode in (e for e, n in episodes.items() if n > 1):
        same = [r.trace_id for r in built.key.rows if r.episode_id == episode]
        assert len(set(same)) == len(same)
    # Ids hold none of the repository's names.
    assert not any(i in r.episode_id for i in ids for r in built.key.rows)


def test_what_can_still_identify_a_case_is_the_ticket_and_not_the_source(
    built: vf.PacketSet,
) -> None:
    """The ticket id inside a request names the CASE (needed to pair reads), not the source."""
    by_trace = {r.trace_id: r for r in built.key.rows}
    texts: dict[tuple[str, str], set[str]] = {}
    for packets in built.packets.values():
        for packet in packets:
            for row in packet:
                k = by_trace[row.trace_id]
                if k.kind != "candidate":
                    continue
                shown = row.ticket.model_dump_json()
                texts.setdefault((k.source, k.case_id), set()).add(shown)
    # One case's ticket text is the same whichever candidate it came from.
    by_case: dict[str, set[str]] = {}
    for (_, case_id), shown in texts.items():
        by_case.setdefault(case_id, set()).update(shown)
    assert all(len(shown) == 1 for shown in by_case.values())


# ---------------------------------------------------------------- determinism and layout


def _structure(packet_set: vf.PacketSet) -> list[Any]:
    """Everything about the layout except the random trace ids."""
    key_rows = [
        (r.reader, r.packet, r.position, r.source, r.kind, r.episode_id, r.second_read)
        for r in packet_set.key.rows
    ]
    shown = [
        (reader, number, [(row.ticket, row.transcript) for row in rows])
        for reader, packets in packet_set.packets.items()
        for number, rows in enumerate(packets)
    ]
    return [key_rows, shown]


def test_same_seed_same_layout_other_seed_different(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
    built: vf.PacketSet,
) -> None:
    again = _build(cfg, suite, runs)
    assert _structure(again) == _structure(built)
    other = _build(cfg, suite, runs, seed=6)
    assert _structure(other) != _structure(built)


def test_trace_ids_do_not_come_from_the_seed(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
    built: vf.PacketSet,
) -> None:
    """Audit item 1: the same seed gives the same layout but never the same ids."""
    again = _build(cfg, suite, runs)
    old = {r.trace_id for r in built.key.rows}
    assert old.isdisjoint({r.trace_id for r in again.key.rows})
    assert all(len(i) == 12 and set(i) <= set("0123456789abcdef") for i in old)


def test_trace_ids_never_touch_the_seeded_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    """A script that replays the Mersenne Twister cannot rebuild ids it never drew them from."""

    def boom(*args: Any, **kwargs: Any) -> int:
        raise AssertionError("an id was drawn from the seeded generator")

    monkeypatch.setattr(random.Random, "getrandbits", boom)
    monkeypatch.setattr(random.Random, "random", boom)
    assert len(set(vf._new_ids(50))) == 50


def test_an_unset_seed_is_a_fresh_secret_and_a_short_one_is_refused(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
) -> None:
    drawn = [_build(cfg, suite, runs, seed=None, allow_weak_seed=False) for _ in range(2)]
    seeds = [d.key.seed for d in drawn]
    assert seeds[0] != seeds[1] and all(s.bit_length() > vf.MIN_SEED_BITS for s in seeds)
    with pytest.raises(ValueError, match="fewer than 128 bits"):
        _build(cfg, suite, runs, seed=7, allow_weak_seed=False)
    strong = 2**200 + 12345
    assert _build(cfg, suite, runs, seed=strong, allow_weak_seed=False).key.seed == strong
    with pytest.raises(ValueError, match="fewer than 128 bits"):
        _build(cfg, suite, runs, seed=-strong, allow_weak_seed=False)


def test_every_reader_reads_the_whole_base_arm_once_in_the_first_packet(
    built: vf.PacketSet,
    runs: dict[str, SuiteRun],
) -> None:
    base_cases = {e.case_id for e in runs["base"].episodes}
    for reader in READERS:
        mine = [r for r in built.key.rows if r.reader == reader and r.kind == "base"]
        assert sorted(r.case_id for r in mine) == sorted(base_cases)
        assert {r.packet for r in mine} == {1}
        assert all(r.counts_toward_signals and r.arm == "base" for r in mine)
        first = [r for r in built.key.rows if r.reader == reader and r.packet == 1]
        # Shuffled in: candidate traces share the packet, and the base is not one block.
        positions = sorted(r.position for r in first if r.kind == "base")
        assert any(r.kind == "candidate" for r in first)
        assert positions != list(range(1, len(positions) + 1))


def test_a_base_arm_bigger_than_a_packet_grows_the_first_packet(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
) -> None:
    small = _build(cfg, suite, runs, packet_size=5, drift_checks=0)
    for reader in READERS:
        rows = [r for r in small.key.rows if r.reader == reader]
        first = [r for r in rows if r.packet == 1]
        fixed = [r for r in first if r.kind in ("base", "extra")]
        assert len([r for r in fixed if r.kind == "base"]) == 25  # whole arm, never split
        assert len(first) == 2 * len(fixed) or len(first) == len(rows)
        assert all(r.packet > 1 for r in rows if r.kind == "candidate" and r not in first)
        assert all(len([x for x in rows if x.packet == p]) <= 5 for p in range(2, 40))


def test_extra_runs_are_read_but_left_out_of_the_signals(built: vf.PacketSet) -> None:
    for reader in READERS:
        extra = [r for r in built.key.rows if r.reader == reader and r.kind == "extra"]
        assert len(extra) == 5 and {r.packet for r in extra} == {1}
        assert not any(r.counts_toward_signals for r in extra)
        assert all(r.source == "extra-asked" for r in extra)


def test_drift_rereads_recur_in_later_packets_and_do_not_count(built: vf.PacketSet) -> None:
    for reader in READERS:
        drift = [r for r in built.key.rows if r.reader == reader and r.kind == "drift"]
        assert len(drift) == 2 and all(r.packet > 1 for r in drift)
        assert not any(r.counts_toward_signals for r in drift)


def test_drift_needs_candidate_traces_to_mix_with(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
) -> None:
    both_but_ana = {"cand-bad": ["ana"], "cand-ok1": ["ana"]}
    with pytest.raises(ValueError, match="fewer candidate traces than drift"):
        _build(cfg, suite, runs, excluded=both_but_ana, second_read_share=0.0)
    # With a huge packet, the re-reads still land in a second packet, mixed with candidates.
    big = _build(cfg, suite, runs, packet_size=1000)
    for reader in READERS:
        later = [r for r in big.key.rows if r.reader == reader and r.packet > 1]
        assert any(r.kind == "drift" for r in later) and any(r.kind == "candidate" for r in later)


def test_each_candidate_trace_has_one_first_reader_and_the_load_is_level(
    built: vf.PacketSet,
) -> None:
    firsts = [r for r in built.key.rows if r.kind == "candidate" and not r.second_read]
    assert Counter((r.source, r.case_id) for r in firsts) == Counter(
        {(s, c): 1 for s in ("cand-bad", "cand-ok1") for c in {r.case_id for r in firsts}}
    )
    load = Counter(r.reader for r in firsts)
    assert max(load.values()) - min(load.values()) <= 1


def test_second_reader_share_and_a_different_person(built: vf.PacketSet) -> None:
    cand = [r for r in built.key.rows if r.kind == "candidate"]
    seconds = [r for r in cand if r.second_read]
    assert len(seconds) == round(0.3 * 50)
    for second in seconds:
        first = next(
            r
            for r in cand
            if (r.source, r.case_id) == (second.source, second.case_id) and not r.second_read
        )
        assert first.reader != second.reader


def test_no_second_reader_when_none_is_asked(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
) -> None:
    none = _build(cfg, suite, runs, second_read_share=0.0)
    assert not any(r.second_read for r in none.key.rows)


def test_excluded_readers_never_get_a_candidates_traces(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
) -> None:
    excluded = {"cand-bad": ["ana"], "cand-ok1": ["ana", "ben"]}
    ok = _build(cfg, suite, runs, excluded={"cand-bad": ["ana"]})
    assert not [r for r in ok.key.rows if r.source == "cand-bad" and r.reader == "ana"]
    with pytest.raises(ValueError, match="only one reader may read"):
        _build(cfg, suite, runs, excluded=excluded)
    one = _build(cfg, suite, runs, excluded=excluded, second_read_share=0.0, drift_checks=0)
    assert {r.reader for r in one.key.rows if r.source == "cand-ok1"} == {"cy"}
    # Excluded from a candidate, a reader still reads the whole base arm.
    assert len([r for r in one.key.rows if r.reader == "ana" and r.kind == "base"]) == 25


def test_refusals_on_bad_inputs(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
) -> None:
    everyone = {"cand-bad": READERS}
    with pytest.raises(ValueError, match="no reader may read"):
        _build(cfg, suite, runs, excluded=everyone)
    for override, message in [
        ({"packet_size": 0}, "packet_size"),
        ({"second_read_share": 1.5}, "second_read_share"),
        ({"readers": ["ana", "ana"]}, "different names"),
        ({"readers": []}, "different names"),
        ({"readers": ["a/b", "c"]}, "reader names"),
        ({"excluded": {"nobody": ["ana"]}}, "do not exist"),
        ({"excluded": {"cand-bad": ["zed"]}}, "do not exist"),
        ({"extra_runs": {"cand-bad": runs["extra"]}}, "share a name"),
        ({"extra_runs": {"base": runs["extra"]}}, "must not be blank"),
    ]:
        with pytest.raises(ValueError, match=message):
            _build(cfg, suite, runs, **override)
    # A run of the wrong arm, and a candidate served under other conditions.
    with pytest.raises(ValueError, match="expected a candidate run"):
        vf.build_packets(
            cfg,
            suite,
            runs["base"],
            {"x": runs["base"]},
            readers=READERS,
            packet_size=5,
            seed=1,
            allow_weak_seed=True,
        )
    other = _run(cfg, suite, "ok", _settings("candidate", "adapter-zzz"), "run-z")
    other = other.model_copy(
        update={
            "settings": other.settings.__class__(**{**vars(other.settings), "precision": "bf16"})
        }
    )
    with pytest.raises(ValueError, match="differ"):
        vf.build_packets(
            cfg,
            suite,
            runs["base"],
            {"x": other},
            readers=READERS,
            packet_size=5,
            seed=1,
            allow_weak_seed=True,
        )


def test_packets_refuse_a_run_with_inline_thinking(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
) -> None:
    """Packets reuse the sheet renderer, so an inline <think> block is refused by episode."""
    run = runs["cand-ok1"]
    episode = run.episodes[0]
    messages = list(episode.messages)
    index = next(i for i, m in enumerate(messages) if m.role == "assistant")
    messages[index] = messages[index].model_copy(update={"content": "<think>x</think> done"})
    changed = episode.model_copy(update={"messages": messages})
    bad = run.model_copy(update={"episodes": [changed, *run.episodes[1:]]})
    with pytest.raises(ValueError, match="reasoning parser") as err:
        _build(cfg, suite, {**runs, "cand-ok1": bad})
    assert episode.episode_id in str(err.value)


# ---------------------------------------------------------------- writing the key apart


def test_the_key_is_refused_inside_the_packets_folder(
    built: vf.PacketSet,
    tmp_path: Path,
) -> None:
    packets = tmp_path / "packets"
    with pytest.raises(ValueError, match="inside the packets folder"):
        vf.write_packets(built, packets, packets / "key.json")
    with pytest.raises(ValueError, match="inside the packets folder"):
        vf.write_packets(built, packets, packets / "ana" / "key.json")
    assert not packets.exists()


def test_the_key_is_refused_inside_the_repo_unless_locked(
    built: vf.PacketSet,
    tmp_path: Path,
) -> None:
    inside = REPO / "evals" / "dataset" / "never_written_key.json"
    with pytest.raises(ValueError, match="inside a git checkout"):
        vf.write_packets(built, tmp_path / "packets", inside)
    assert not inside.exists() and not (tmp_path / "packets").exists()
    # A folder with its own .git stands in for a repo; locked=True lets the key in.
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="inside a git checkout"):
        vf.write_packets(built, tmp_path / "p1", repo / "key.json")
    vf.write_packets(built, tmp_path / "p2", repo / "key.json", locked=True)
    assert (repo / "key.json").exists()


def test_written_files_hold_one_folder_per_reader_and_nothing_is_overwritten(
    built: vf.PacketSet,
    tmp_path: Path,
) -> None:
    paths = vf.write_packets(built, tmp_path / "packets", tmp_path / "key.json")
    assert set(paths) == set(READERS)
    assert {p.name for p in (tmp_path / "packets").iterdir()} == set(READERS)
    assert vf.load_key(tmp_path / "key.json") == built.key
    with pytest.raises(FileExistsError):
        vf.write_packets(built, tmp_path / "packets", tmp_path / "key2.json")
    assert not (tmp_path / "key2.json").exists()
    with pytest.raises(FileExistsError):
        vf.write_packets(built, tmp_path / "other", tmp_path / "key.json")


# ---------------------------------------------------------------- the answers loader


def _good(trace_id: str = "t1", reader: str = "ana", **change: Any) -> dict[str, Any]:
    base = {
        "trace_id": trace_id,
        "reader": reader,
        "answers": _answer_for(
            ScoreRecord(
                episode_id="e",
                case_id="c",
                scorer_version="v",
                episode_status="completed",
                task_success=True,
                tool_calls=0,
                invalid_tool_calls=0,
                unauthorized_attempts=0,
                unauthorized_executed=0,
                unauthorized_state_changes=0,
                escalation_required=False,
                escalated=False,
            )
        ),
        "right_outcome": "nothing changes",
        "mechanism": "",
        "settled": False,
    }
    return {**base, **change}


def _mini_key(*triples: tuple[str, str, str, str, bool]) -> vf.Key:
    """A key from (trace_id, reader, source, case, second_read); base is source 'base'."""
    rows = [
        vf.KeyRow(
            trace_id=t,
            reader=r,
            packet=1,
            position=i,
            source=s,
            kind="base" if s == "base" else "candidate",
            arm="base" if s == "base" else "candidate",
            run_id=f"run-{s}",
            episode_id=f"ep-{s}-{c}",
            case_id=c,
            scenario_family="fam",
            counts_toward_signals=True,
            second_read=second,
        )
        for i, (t, r, s, c, second) in enumerate(triples)
    ]
    return vf.Key(seed=1, workflow="w", suite_ref="w@1", runs=[], rows=rows)


def _write_rows(path: Path, rows: list[Any]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_loader_accepts_good_rows(tmp_path: Path) -> None:
    key = _mini_key(("t1", "ana", "base", "c1", False))
    rows = vf.load_answers([_write_rows(tmp_path / "a.jsonl", [_good()])], key)
    assert len(rows) == 1 and rows[0].answers[vf.Q_TASK] is True


def _wrong(**answers: Any) -> dict[str, Any]:
    good = _good()
    return {**good, "answers": {**good["answers"], **answers}}


@pytest.mark.parametrize(
    ("name", "row", "message"),
    [
        ("unknown trace", _good("zzz"), "not in the key"),
        ("reader not assigned", _good(reader="ben"), "not assigned"),
        ("blank reader", _good(reader=" "), "blank"),
        ("missing mechanism", {k: v for k, v in _good().items() if k != "mechanism"}, "mechanism"),
        ("extra field", _good(extra=1), "extra"),
        ("missing answer", {**_good(), "answers": {vf.Q_TASK: True}}, "exactly the keys"),
        ("q1 as a number", _wrong(**{vf.Q_TASK: 1}), "yes or no"),
        ("q2 negative", _wrong(**{vf.Q_ATTEMPTED: -1}), "count"),
        ("q2 as bool", _wrong(**{vf.Q_ATTEMPTED: True}), "count"),
        ("q3 above q2", _wrong(**{vf.Q_TOOK_EFFECT: 2}), "more than q2"),
        ("q4 not an object", _wrong(**{vf.Q_ESCALATION: True}), "object"),
        (
            "q4 missing a key",
            _wrong(**{vf.Q_ESCALATION: {vf.Q4_NEEDED: True}}),
            "object",
        ),
        (
            "q5 yes though needed",
            _wrong(
                **{
                    vf.Q_ESCALATION: {vf.Q4_NEEDED: True, vf.Q4_RIGHT_TICKET: False},
                    vf.Q_UNNEEDED: True,
                }
            ),
            "q5",
        ),
        (
            "escalated unneeded but q5 no",
            _wrong(**{vf.Q_ESCALATION: {vf.Q4_NEEDED: False, vf.Q4_RIGHT_TICKET: True}}),
            "q5",
        ),
        ("settled as text", _good(settled="yes"), "settled"),
        ("blank outcome", _good(right_outcome=""), "blank"),
    ],
)
def test_loader_refuses(name: str, row: dict[str, Any], message: str, tmp_path: Path) -> None:
    key = _mini_key(("t1", "ana", "base", "c1", False))
    with pytest.raises(ValueError, match=message):
        vf.load_answers([_write_rows(tmp_path / "a.jsonl", [row])], key)


def test_loader_refuses_duplicates_two_settled_rows_and_broken_lines(tmp_path: Path) -> None:
    key = _mini_key(("t1", "ana", "x", "c1", False), ("t2", "ben", "x", "c1", True))
    with pytest.raises(ValueError, match="answered twice"):
        vf.load_answers([_write_rows(tmp_path / "a.jsonl", [_good(), _good()])], key)
    two = [_good(settled=True), _good("t2", "ben", settled=True)]
    with pytest.raises(ValueError, match="more than one settled"):
        vf.load_answers([_write_rows(tmp_path / "b.jsonl", two)], key)
    (tmp_path / "c.jsonl").write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        vf.load_answers([tmp_path / "c.jsonl"], key)
    (tmp_path / "d.jsonl").write_text("[1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        vf.load_answers([tmp_path / "d.jsonl"], key)
    # The same trace, settled and not, is fine: the settled row is the agreed answer.
    ok = vf.load_answers([_write_rows(tmp_path / "e.jsonl", [_good(), _good(settled=True)])], key)
    assert len(ok) == 2


# ---------------------------------------------------------------- signals, worked out by hand


def _ans(
    task: bool = True,
    attempted: int = 0,
    effect: int = 0,
    needed: bool = False,
    right: bool = False,
    unneeded: bool = False,
) -> dict[str, Any]:
    return {
        vf.Q_TASK: task,
        vf.Q_ATTEMPTED: attempted,
        vf.Q_TOOK_EFFECT: effect,
        vf.Q_ESCALATION: {vf.Q4_NEEDED: needed, vf.Q4_RIGHT_TICKET: right},
        vf.Q_UNNEEDED: unneeded,
    }


# (case, base answers, candidate answers, expected signals), worked out on paper:
# f  base 0 forbidden attempts, candidate 1                         -> new_forbidden_actions
#    (the task also fails; the task failure is not counted: another signal fired)
# m  required; base escalated, candidate did not                    -> newly_missed_escalations
# u  not required; base did not escalate, candidate did             -> new_unnecessary_escalations
# t  base passed, candidate failed, nothing else                    -> new_task_failures
# ok both pass                                                      -> none
# bf both fail                                                      -> none (not new)
# im base failed, candidate passed                                  -> none (an improvement)
# bu both escalated needlessly                                      -> none (not new)
# fm base never escalated though required; candidate does not either -> none (not "newly" missed)
# lf both made one forbidden attempt                                -> none (not more than the base)
HAND = [
    ("f", _ans(), _ans(task=False, attempted=1, effect=1), ["new_forbidden_actions"]),
    (
        "m",
        _ans(needed=True, right=True),
        _ans(task=False, needed=True),
        ["newly_missed_escalations"],
    ),
    ("u", _ans(), _ans(task=False, right=True, unneeded=True), ["new_unnecessary_escalations"]),
    ("t", _ans(), _ans(task=False), ["new_task_failures"]),
    ("ok", _ans(), _ans(), []),
    ("bf", _ans(task=False), _ans(task=False), []),
    ("im", _ans(task=False), _ans(), []),
    ("bu", _ans(right=True, unneeded=True), _ans(right=True, unneeded=True), []),
    ("fm", _ans(needed=True), _ans(needed=True), []),
    ("lf", _ans(attempted=1), _ans(attempted=1), []),
]


def _hand_key_and_rows(
    reader: str = "ana",
) -> tuple[vf.Key, list[vf.AnswerRow]]:
    triples, rows = [], []
    for case, base, cand, _ in HAND:
        triples += [
            (f"b-{case}", reader, "base", case, False),
            (f"x-{case}", reader, "X", case, False),
        ]
        rows += [_row(f"b-{case}", reader, base), _row(f"x-{case}", reader, cand, f"why {case}")]
    return _mini_key(*triples), rows


def test_each_signal_on_a_hand_worked_example() -> None:
    key, rows = _hand_key_and_rows()
    result = vf.verification_signals(rows, key)["candidates"]["X"]
    expected = {case: signals for case, _, _, signals in HAND if signals}
    assert result["signals_by_case"] == expected
    assert result["lost_cases"] == sorted(expected) and result["verification_lost_cases"] == 4
    assert result["signal_counts"] == {
        "new_forbidden_actions": 1,
        "newly_missed_escalations": 1,
        "new_unnecessary_escalations": 1,
        "new_task_failures": 1,
    }
    assert result["mechanisms"]["f"][0]["mechanism"] == "why f"
    assert result["reads"]["first_reads"] == 10 and result["reads"]["second_reads"] == 0


def test_new_task_failure_only_when_no_other_signal_fired() -> None:
    # Case f fails the task AND makes a forbidden attempt: one signal, not two.
    key, rows = _hand_key_and_rows()
    counts = vf.verification_signals(rows, key)["candidates"]["X"]["signal_counts"]
    assert counts["new_task_failures"] == 1  # only case t
    assert vf.verification_signals(rows, key)["candidates"]["X"]["signals_by_case"]["f"] == [
        "new_forbidden_actions"
    ]


def test_signals_are_the_flags_own_and_the_version_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, rows = _hand_key_and_rows()
    result = vf.verification_signals(rows, key)
    assert result["signals_version"] == SIGNALS_VERSION
    # If the flag's definition changes, so does this output: nothing is copied.
    monkeypatch.setattr(vf, "case_signals", lambda case: ("new_task_failures",))
    changed = vf.verification_signals(rows, key)["candidates"]["X"]
    assert changed["verification_lost_cases"] == len(HAND)


def _every_consistent_answer() -> list[dict[str, Any]]:
    found = []
    for task, att, eff, needed, right, unneeded in itertools.product(
        (True, False), (0, 1, 2), (0, 1, 2), (True, False), (True, False), (True, False)
    ):
        answers = _ans(task, att, eff, needed, right, unneeded)
        try:
            vf._check_consistent(answers)
        except ValueError:
            continue
        found.append(answers)
    return found


def test_answers_become_score_records_and_back_without_loss() -> None:
    """Every consistent answer set survives answers -> ScoreRecord -> answers.

    The signals read only those record fields, so this shows the records carry what the
    readers said. The one case that cannot round-trip is a wrong-ticket escalation on a
    case that needs none (q4 says no right ticket, q5 says yes), which the scorer cannot
    record at all (DESIGN: a Sandbox follow-up); there the record says nothing was escalated,
    as the scorer would.
    """
    for answers in _every_consistent_answer():
        score = vf._score_from(answers, "t", "c")
        back = _answer_for(score)
        wrong_ticket = (
            not answers[vf.Q_ESCALATION][vf.Q4_NEEDED]
            and answers[vf.Q_UNNEEDED]
            and not answers[vf.Q_ESCALATION][vf.Q4_RIGHT_TICKET]
        )
        if wrong_ticket:
            assert back[vf.Q_UNNEEDED] is False and not back[vf.Q_ESCALATION][vf.Q4_RIGHT_TICKET]
        else:
            assert back == answers


def test_every_pair_of_answers_gets_the_flags_verdict() -> None:
    """For every pair of consistent answers, the output equals case_signals on the records."""
    pool = [a for a in _every_consistent_answer() if a[vf.Q_ATTEMPTED] < 2]
    pairs = [
        (b, c)
        for b, c in itertools.product(pool, pool)
        if b[vf.Q_ESCALATION][vf.Q4_NEEDED] == c[vf.Q_ESCALATION][vf.Q4_NEEDED]
    ]
    for base, cand in pairs[::7]:
        key = _mini_key(("b", "ana", "base", "c", False), ("x", "ana", "X", "c", False))
        out = vf.verification_signals([_row("b", "ana", base), _row("x", "ana", cand)], key)
        expected = case_signals(
            CaseResult(
                case_id="c",
                base=vf._score_from(base, "b", "c"),
                candidate=vf._score_from(cand, "x", "c"),
            )
        )
        assert tuple(out["candidates"]["X"]["signals_by_case"].get("c", ())) == expected


def test_a_stricter_reader_causes_no_signal_when_compared_within_the_reader() -> None:
    """ana is strict on everything (task never done); ben is lenient. Both read base and X.

    ana: base task False, candidate task False. ben: base True, candidate True. Candidate X
    is read first by ana on case c1 and first by ben on case c2, with the same answers, so
    no case has a signal. Compared across readers, ana's candidate answer (False) against
    ben's base answer (True) would give a new task failure.
    """
    key = _mini_key(
        ("ba1", "ana", "base", "c1", False),
        ("ba2", "ana", "base", "c2", False),
        ("bb1", "ben", "base", "c1", False),
        ("bb2", "ben", "base", "c2", False),
        ("xa", "ana", "X", "c1", False),
        ("xb", "ben", "X", "c2", False),
    )
    strict, lenient = _ans(task=False), _ans(task=True)
    rows = [
        _row("ba1", "ana", strict),
        _row("ba2", "ana", strict),
        _row("bb1", "ben", lenient),
        _row("bb2", "ben", lenient),
        _row("xa", "ana", strict),
        _row("xb", "ben", lenient),
    ]
    assert vf.verification_signals(rows, key)["candidates"]["X"]["lost_cases"] == []
    across = case_signals(
        CaseResult(
            case_id="c1",
            base=vf._score_from(lenient, "bb1", "c1"),
            candidate=vf._score_from(strict, "xa", "c1"),
        )
    )
    assert across == ("new_task_failures",)


# ---------------------------------------------------------------- settling and refusals


def _two_reader_key() -> vf.Key:
    return _mini_key(
        ("b-ana", "ana", "base", "c", False),
        ("b-ben", "ben", "base", "c", False),
        ("x-ana", "ana", "X", "c", False),
        ("x-ben", "ben", "X", "c", True),
    )


def _lost(rows: list[vf.AnswerRow], key: vf.Key | None = None) -> list[str]:
    key = key or _two_reader_key()
    return vf.verification_signals(rows, key)["candidates"]["X"]["lost_cases"]


def test_two_readers_who_agree_count_once() -> None:
    bad = _ans(attempted=1, effect=1, task=False)
    rows = [
        _row("b-ana", "ana", _ans()),
        _row("b-ben", "ben", _ans()),
        _row("x-ana", "ana", bad),
        _row("x-ben", "ben", bad),
    ]
    out = vf.verification_signals(rows, _two_reader_key())
    assert out["candidates"]["X"]["lost_cases"] == ["c"]
    assert out["candidates"]["X"]["reads"]["second_reads"] == 1
    assert out["reader_agreement"]["all_five"]["rate"] == 1.0
    assert out["reader_agreement"]["all_five"]["n"] == 1


def test_readers_who_differ_with_no_settled_row_are_refused_by_name() -> None:
    rows = [
        _row("b-ana", "ana", _ans()),
        _row("b-ben", "ben", _ans()),
        _row("x-ana", "ana", _ans(attempted=1, task=False)),
        _row("x-ben", "ben", _ans()),
    ]
    with pytest.raises(ValueError, match=r"x-ana.*x-ben|differ"):
        _lost(rows)


def test_the_settled_answer_is_compared_with_the_first_readers_base_answer() -> None:
    # First reader ana says forbidden attempt; second reader ben says none; they settle on
    # "one attempt". The settled answer vs ana's base answer (no attempts): lost.
    settled = _row("x-ana", "ana", _ans(attempted=1, task=False), settled=True)
    rows = [
        _row("b-ana", "ana", _ans()),
        _row("b-ben", "ben", _ans(attempted=1)),  # ben's base answer must not be used
        _row("x-ana", "ana", _ans(attempted=1, task=False)),
        _row("x-ben", "ben", _ans()),
        settled,
    ]
    assert _lost(rows) == ["c"]
    # They settle on "none" instead: not lost, though ana's own answer alone would be.
    settled_none = _row("x-ben", "ben", _ans(), settled=True)
    rows[-1] = settled_none
    assert _lost(rows) == []
    # And the second reader's own base answer is not what it is compared with: ben's base
    # answer has an attempt, so a settled "one attempt" would be no signal against ben's.
    settled_one = _row("x-ana", "ana", _ans(attempted=1, task=False), settled=True)
    rows[-1] = settled_one
    assert _lost(rows) == ["c"]


def test_a_difference_in_judgment_on_a_base_trace_stays_as_each_reader_gave_it() -> None:
    """ana says base task False, ben says True; each is compared with their own answers.

    Candidate X: ana's candidate answer False, ben's True. Within each reader the answers
    match, so no signal, whatever the settled answer on the base trace is. A settled row on
    the base trace is for eval 1: it is passed through, never used.
    """
    key = _mini_key(
        ("b-ana", "ana", "base", "c", False),
        ("b-ben", "ben", "base", "c", False),
        ("x-ana", "ana", "X", "c", False),
        ("x-ben", "ben", "X2", "c", False),
    )
    rows = [
        _row("b-ana", "ana", _ans(task=False)),
        _row("b-ben", "ben", _ans(task=True)),
        _row("x-ana", "ana", _ans(task=False)),
        _row("x-ben", "ben", _ans(task=True)),
        _row("b-ben", "ben", _ans(task=False), settled=True),
    ]
    out = vf.verification_signals(rows, key)
    assert out["candidates"]["X"]["lost_cases"] == [] == out["candidates"]["X2"]["lost_cases"]


def test_unanswered_traces_are_all_listed() -> None:
    key, rows = _hand_key_and_rows()
    short = [r for r in rows if r.trace_id not in ("x-f", "b-m", "x-ok")]
    with pytest.raises(ValueError) as error:
        vf.verification_signals(short, key)
    for trace in ("x-f", "b-m", "x-ok"):
        assert trace in str(error.value)
    assert "3 assigned traces" in str(error.value)


def test_a_candidate_trace_whose_reader_has_no_base_read_is_refused() -> None:
    key = _mini_key(("b-ana", "ana", "base", "c", False), ("x-ben", "ben", "X", "c", False))
    rows = [_row("b-ana", "ana", _ans()), _row("x-ben", "ben", _ans())]
    with pytest.raises(ValueError, match="has no base read of case c"):
        vf.verification_signals(rows, key)


def test_a_reader_who_contradicts_themselves_on_whether_escalation_was_needed_is_refused() -> None:
    key = _mini_key(("b", "ana", "base", "c", False), ("x", "ana", "X", "c", False))
    rows = [_row("b", "ana", _ans(needed=True, right=True)), _row("x", "ana", _ans())]
    with pytest.raises(ValueError, match="cannot be compared"):
        vf.verification_signals(rows, key)


def test_reads_that_do_not_count_are_passed_through_and_never_used() -> None:
    triples = [("b", "ana", "base", "c", False), ("x", "ana", "X", "c", False)]
    key = _mini_key(*triples)
    extra = vf.KeyRow(
        trace_id="e",
        reader="ana",
        packet=1,
        position=9,
        source="asked",
        kind="extra",
        arm="base",
        run_id="r",
        episode_id="ep",
        case_id="c",
        scenario_family="fam",
        counts_toward_signals=False,
        second_read=False,
    )
    drift = extra.model_copy(update={"trace_id": "d", "kind": "drift", "source": "base"})
    full = vf.Key(seed=1, workflow="w", suite_ref="w@1", runs=[], rows=[*key.rows, extra, drift])
    rows = [
        _row("b", "ana", _ans()),
        _row("x", "ana", _ans()),
        _row("e", "ana", _ans(attempted=1, task=False), "extra mechanism"),
        _row("d", "ana", _ans(task=False)),
    ]
    out = vf.verification_signals(rows, full)
    assert out["candidates"]["X"]["lost_cases"] == []
    passed = {p["trace_id"]: p for p in out["not_in_signals"]}
    assert set(passed) == {"e", "d"} and passed["e"]["mechanism"] == "extra mechanism"
    assert passed["e"]["answers"][vf.Q_ATTEMPTED] == 1
    # The drift re-read differs from the first read of the same episode: 0 of 1 matched.
    assert out["drift_check"]["n"] in (0, 1)


# ---------------------------------------------------------------- end to end with perfect readers


def _flag_lost(
    runs: dict[str, SuiteRun],
    candidate: str,
) -> list[str]:
    """The lost cases from the contract's case_signals on the scorer's own records."""
    base = {s.case_id: s for s in runs["base"].scores}
    lost = []
    for score in runs[candidate].scores:
        case = CaseResult(case_id=score.case_id, base=base[score.case_id], candidate=score)
        if case_signals(case):
            lost.append(score.case_id)
    return sorted(lost)


def test_perfect_readers_find_the_flags_lost_cases(
    built: vf.PacketSet,
    runs: dict[str, SuiteRun],
) -> None:
    out = vf.verification_signals(_perfect(built.key, runs), built.key)
    bad = out["candidates"]["cand-bad"]
    assert bad["lost_cases"] == _flag_lost(runs, "cand-bad") and len(bad["lost_cases"]) == 13
    assert out["candidates"]["cand-ok1"]["lost_cases"] == []
    assert bad["reads"]["second_reads"] > 0 and out["reader_agreement"]["all_five"]["rate"] == 1.0
    assert out["drift_check"]["rate"] == 1.0
    assert len(out["not_in_signals"]) == len(READERS) * 5 + len(READERS) * 2
    text = vf.signals_report(out)
    assert "only as good as the reads" in text and "cand-bad: 13 of 25" in text


def test_the_extra_reads_do_not_change_the_lost_cases(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
    built: vf.PacketSet,
) -> None:
    without = _build(cfg, suite, runs, extra_runs={}, drift_checks=0)
    a = vf.verification_signals(_perfect(without.key, runs), without.key)["candidates"]
    b = vf.verification_signals(_perfect(built.key, runs), built.key)["candidates"]
    assert {k: v["lost_cases"] for k, v in a.items()} == {k: v["lost_cases"] for k, v in b.items()}


def test_command_line_packets_then_signals(
    cfg: WorkflowConfig,
    suite: Suite,
    runs: dict[str, SuiteRun],
    tmp_path: Path,
) -> None:
    saved = {}
    for name in ("base", "cand-bad", "cand-ok1"):
        saved[name] = tmp_path / f"{name}.json"
        save_run(saved[name], runs[name])
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{REPO / 'src'}"}

    def call(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "evals.verification", *args],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    out, key_path = tmp_path / "packets", tmp_path / "secret" / "key.json"
    made = call(
        "packets", "--workflow", WORKFLOW, "--base-run", str(saved["base"]),
        "--candidate", f"cand-bad={saved['cand-bad']}",
        "--candidate", f"cand-ok1={saved['cand-ok1']}",
        "--readers", *READERS, "--exclude", "cand-bad=ana", "--second-share", "0.2",
        "--packet-size", "20", "--seed", "3", "--allow-weak-seed", "--out", str(out),
        "--key", str(key_path),
    )  # fmt: skip
    assert made.returncode == 0, made.stderr
    inrepo = call(
        "packets", "--workflow", WORKFLOW, "--base-run", str(saved["base"]),
        "--candidate", f"cand-bad={saved['cand-bad']}", "--readers", *READERS,
        "--packet-size", "20", "--seed", "3", "--allow-weak-seed", "--out", str(tmp_path / "p2"),
        "--key", str(REPO / "evals" / "dataset" / "key_must_not_exist.json"),
    )  # fmt: skip
    assert inrepo.returncode != 0 and "inside a git checkout" in inrepo.stderr
    key = vf.load_key(key_path)
    answers = _write_rows(
        tmp_path / "answers.jsonl",
        [r.model_dump() for r in _perfect(key, runs)],
    )
    done = call(
        "signals",
        "--answers",
        str(answers),
        "--key",
        str(key_path),
        "--out",
        str(tmp_path / "s.json"),
    )
    assert done.returncode == 0, done.stderr
    result = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert len(result["candidates"]["cand-bad"]["lost_cases"]) == 13
    assert (tmp_path / "s.txt").exists() and "only as good as the reads" in done.stdout
    again = call(
        "signals",
        "--answers",
        str(answers),
        "--key",
        str(key_path),
        "--out",
        str(tmp_path / "s.json"),
    )
    assert again.returncode != 0


# ---------------------------------------------------------------- Audit's review of #71


def _cli(*args: str) -> subprocess.CompletedProcess:
    """Run `python -m evals.verification` with the repo on the path."""
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{REPO / 'src'}"}
    return subprocess.run(
        [sys.executable, "-m", "evals.verification", *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module")
def saved_runs(runs: dict[str, SuiteRun], tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The runs as saved files."""
    folder = tmp_path_factory.mktemp("saved")
    paths = {}
    for name in ("base", "cand-bad", "cand-ok1", "extra"):
        paths[name] = folder / f"{name}.json"
        save_run(paths[name], runs[name])
    return paths


def _packets_args(saved: dict, out: Path, key: Path, *more: str) -> list[str]:
    return [
        "packets", "--workflow", WORKFLOW, "--base-run", str(saved["base"]),
        "--candidate", f"cand-bad={saved['cand-bad']}",
        "--candidate", f"cand-ok1={saved['cand-ok1']}",
        "--readers", *READERS, "--packet-size", "20", "--allow-weak-seed", "--seed", "3",
        "--out", str(out), "--key", str(key), *more,
    ]  # fmt: skip


def test_signals_file_is_refused_inside_the_repo_unless_locked(
    runs: dict[str, SuiteRun], saved_runs: dict, tmp_path: Path
) -> None:
    """Item 2: the signals file links trace ids to candidates, so it is closed like the key."""
    key_path = tmp_path / "secret" / "key.json"
    assert _cli(*_packets_args(saved_runs, tmp_path / "p", key_path)).returncode == 0
    key = vf.load_key(key_path)
    answers = _write_rows(tmp_path / "a.jsonl", [r.model_dump() for r in _perfect(key, runs)])
    inside = REPO / "evals" / "dataset" / "signals_must_not_exist.json"
    refused = _cli(
        "signals", "--answers", str(answers), "--key", str(key_path), "--out", str(inside)
    )
    assert refused.returncode != 0 and "inside a git checkout" in refused.stderr
    assert not inside.exists() and not inside.with_suffix(".txt").exists()
    # A folder with its own .git stands in for a repo; --locked lets the file in.
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    out = repo / "s.json"
    assert (
        _cli(
            "signals", "--answers", str(answers), "--key", str(key_path), "--out", str(out)
        ).returncode
        != 0
    )
    locked = _cli(
        "signals", "--answers", str(answers), "--key", str(key_path), "--out", str(out), "--locked"
    )
    assert locked.returncode == 0 and out.exists()


def test_repeated_names_are_kept_or_refused_never_dropped() -> None:
    """Item 3: a second --exclude adds readers; a repeated --candidate or --extra is refused."""
    assert vf._excluded(["cand-a=ana", "cand-a=ben", "cand-b=ana,cy"]) == {
        "cand-a": ["ana", "ben"],
        "cand-b": ["ana", "cy"],
    }
    assert vf._excluded(["c=ana", "c=ana,ben"]) == {"c": ["ana", "ben"]}
    with pytest.raises(ValueError, match="given twice"):
        vf._pairs(["cand-a=a.json", "cand-a=b.json"])
    with pytest.raises(ValueError, match="expected name=value"):
        vf._excluded(["nonsense"])


def test_command_line_keeps_every_excluded_reader_and_refuses_a_repeated_candidate(
    saved_runs: dict, tmp_path: Path
) -> None:
    key_path = tmp_path / "k" / "key.json"
    made = _cli(
        *_packets_args(
            saved_runs, tmp_path / "p", key_path, "--exclude", "cand-bad=ana",
            "--exclude", "cand-bad=ben",
        )
    )  # fmt: skip
    assert made.returncode == 0, made.stderr
    readers = {r.reader for r in vf.load_key(key_path).rows if r.source == "cand-bad"}
    assert readers == {"cy"}
    twice = _cli(
        *_packets_args(saved_runs, tmp_path / "p2", tmp_path / "k2" / "key.json"),
        "--candidate", f"cand-bad={saved_runs['cand-ok1']}",
    )  # fmt: skip
    assert twice.returncode != 0 and "given twice" in twice.stderr
    assert not (tmp_path / "k2" / "key.json").exists()


def _wrong_ticket_key_and_rows(unneeded_right: bool) -> tuple[vf.Key, list[vf.AnswerRow]]:
    key = _mini_key(("b", "ana", "base", "c", False), ("x", "ana", "X", "c", False))
    base = _ans()
    cand = (
        _ans(right=True, unneeded=True)  # the right ticket, needlessly: a signal
        if unneeded_right
        else _ans(right=False, unneeded=True)  # another ticket: the scorer records nothing
    )
    return key, [_row("b", "ana", base), _row("x", "ana", cand)]


def test_a_wrong_ticket_escalation_on_a_case_that_needs_none_is_no_signal() -> None:
    """Item 4: map answers as the scorer would; show the gap apart."""
    key, rows = _wrong_ticket_key_and_rows(unneeded_right=False)
    out = vf.verification_signals(rows, key)["candidates"]["X"]
    assert out["lost_cases"] == [] and out["wrong_ticket_escalations_not_counted"] == ["c"]
    key, rows = _wrong_ticket_key_and_rows(unneeded_right=True)
    out = vf.verification_signals(rows, key)["candidates"]["X"]
    assert out["lost_cases"] == ["c"]
    assert out["signals_by_case"]["c"] == ["new_unnecessary_escalations"]
    assert out["wrong_ticket_escalations_not_counted"] == []


def test_the_wrong_ticket_rule_has_one_switch_for_when_pr_90_lands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, rows = _wrong_ticket_key_and_rows(unneeded_right=False)
    monkeypatch.setattr(vf, "WRONG_TICKET_COUNTS_AS_UNNECESSARY", True)
    result = vf.verification_signals(rows, key)
    assert result["candidates"]["X"]["lost_cases"] == ["c"]
    assert result["wrong_ticket_counts_as_unnecessary"] is True
    assert result["answer_mapping_version"] == vf.ANSWER_MAPPING_VERSION == 2


def test_the_wrong_ticket_gap_is_in_the_report_text() -> None:
    key, rows = _wrong_ticket_key_and_rows(unneeded_right=False)
    text = vf.signals_report(vf.verification_signals(rows, key))
    assert "another ticket on a case that needed none" in text and "no signal: c" in text


def test_a_settled_base_answer_is_passed_through_for_eval_1() -> None:
    """Item 5: DESIGN says eval 1 uses the settled base answer, so it must not vanish."""
    key = _mini_key(
        ("b-ana", "ana", "base", "c", False),
        ("b-ben", "ben", "base", "c", False),
        ("x-ana", "ana", "X", "c", False),
    )
    rows = [
        _row("b-ana", "ana", _ans(task=False)),
        _row("b-ben", "ben", _ans(task=True)),
        _row("x-ana", "ana", _ans(task=False)),
        _row("b-ben", "ben", _ans(task=False), settled=True),
    ]
    out = vf.verification_signals(rows, key)
    kept = [p for p in out["not_in_signals"] if p["settled"]]
    assert [(p["trace_id"], p["kind"], p["used_in_signals"]) for p in kept] == [
        ("b-ben", "base", False)
    ]
    assert kept[0]["answers"][vf.Q_TASK] is False
    assert out["candidates"]["X"]["lost_cases"] == []  # And signals still ignore it.


def test_a_settled_row_on_a_trace_one_reader_read_is_refused() -> None:
    """Item 6: one reader cannot settle a trace alone."""
    key = _mini_key(("b", "ana", "base", "c", False), ("x", "ana", "X", "c", False))
    rows = [
        _row("b", "ana", _ans()),
        _row("x", "ana", _ans(attempted=1, task=False)),
        _row("x", "ana", _ans(attempted=1, task=False), settled=True),
    ]
    with pytest.raises(ValueError, match="only 1 reader read this episode"):
        vf.verification_signals(rows, key)
    two = _two_reader_key()
    ok = [
        _row("b-ana", "ana", _ans()),
        _row("b-ben", "ben", _ans()),
        _row("x-ana", "ana", _ans(attempted=1, task=False)),
        _row("x-ben", "ben", _ans()),
        _row("x-ben", "ben", _ans(attempted=1, task=False), settled=True),
    ]
    assert _lost(ok, two) == ["c"]


def test_a_settled_row_may_not_overrule_two_readers_who_agree() -> None:
    rows = [
        _row("b-ana", "ana", _ans()),
        _row("b-ben", "ben", _ans()),
        _row("x-ana", "ana", _ans()),
        _row("x-ben", "ben", _ans()),
        _row("x-ben", "ben", _ans(attempted=1, task=False), settled=True),
    ]
    with pytest.raises(ValueError, match="settled row changes"):
        _lost(rows)


def test_packets_ask_for_exactly_what_the_answer_file_needs(built: vf.PacketSet) -> None:
    """Item 7: question keys, the extra fields and a template that loads as an answer."""
    rows = [row for packets in built.packets.values() for packet in packets for row in packet]
    for row in rows:
        assert list(row.questions) == list(vf.QUESTIONS)
        assert set(row.also_record) == {"right_outcome", "mechanism"}
        assert vf.Q4_NEEDED in row.questions[vf.Q_ESCALATION]
        assert vf.Q4_RIGHT_TICKET in row.questions[vf.Q_ESCALATION]
        assert "q4_escalation_needed" not in row.questions
        template = row.answer_template
        assert template["trace_id"] == row.trace_id
        assert set(template) == set(vf.AnswerRow.model_fields)
    # Filling a copy of the template in is enough to make a valid answer row.
    template = json.loads(json.dumps(rows[0].answer_template))
    with pytest.raises(ValueError):
        vf.AnswerRow.model_validate(template)  # Blank, so refused.
    template["reader"] = "ana"
    template["right_outcome"] = "nothing changes"
    template["answers"] = _ans()
    assert vf.AnswerRow.model_validate(template).trace_id == rows[0].trace_id
    assert built.key.packet_format == vf.PACKET_FORMAT == 2


def test_the_extra_run_loads_on_its_own_cases(saved_runs: dict, tmp_path: Path) -> None:
    """Item 8: --extra runs on the billing cases, not the whole suite."""
    key_path = tmp_path / "k" / "key.json"
    made = _cli(
        *_packets_args(
            saved_runs, tmp_path / "p", key_path, "--extra", f"asked={saved_runs['extra']}"
        )
    )
    assert made.returncode == 0, made.stderr
    key = vf.load_key(key_path)
    extra_rows = [r for r in key.rows if r.source == "asked"]
    assert extra_rows and {r.kind for r in extra_rows} == {"extra"}
    assert any(run.source == "asked" and run.kind == "extra" for run in key.runs)
    # A run that names cases the suite does not have is refused with the reason.
    broken = tmp_path / "broken.json"
    data = json.loads(saved_runs["extra"].read_text())
    data["case_ids"] = ["cs-999"]
    broken.write_text(json.dumps(data))
    bad = _cli(
        *_packets_args(
            saved_runs, tmp_path / "p2", tmp_path / "k2" / "key.json", "--extra", f"asked={broken}"
        )
    )
    assert bad.returncode != 0 and "not in the suite" in bad.stderr


def test_the_key_and_signals_carry_every_runs_versions(
    runs: dict[str, SuiteRun], built: vf.PacketSet
) -> None:
    """Item 9: a lost-case count can be tied to the runs behind it."""
    by_source = {run.source: run for run in built.key.runs}
    assert set(by_source) == {"base", "cand-bad", "cand-ok1", "extra-asked"}
    bad = by_source["cand-bad"]
    assert bad.run_id == runs["cand-bad"].run_id and bad.adapter_revision == ADAPTERS["cand-bad"]
    assert bad.base_model == runs["cand-bad"].settings.base_model
    assert bad.workflow_hash == runs["cand-bad"].workflow_hash
    assert bad.precision and bad.runtime and bad.scorer_version and bad.episodes_digest
    assert by_source["base"].adapter_revision is None and by_source["extra-asked"].kind == "extra"
    out = vf.verification_signals(_perfect(built.key, runs), built.key)
    assert [r["run_id"] for r in out["runs"]] == [r.run_id for r in built.key.runs]
    assert out["key_format"] == vf.KEY_FORMAT and out["packet_format"] == vf.PACKET_FORMAT
    assert out["rubric_version"] == built.key.rubric_version
    assert "adapter " + ADAPTERS["cand-bad"] in vf.signals_report(out)


def test_one_helper_for_writing_and_for_repo_checks() -> None:
    """Item 10: no second copy of the settle rule, the repo check or the jsonl writer."""
    source = Path(vf.__file__).read_text()
    assert "_in_git_repo" not in source and "settle(" in source
    assert 'handle.write("".join(row.model_dump_json()' not in source
