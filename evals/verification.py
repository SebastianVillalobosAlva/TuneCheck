"""Blind verification for eval 2 (evals/DESIGN.md, "Keeping readers blind" and "Ground truth").

People read the verification traces of the base and of every trained candidate. This
module is the link between those reads and the eval 2 harness:

    packets  builds anonymised packets for each reader, and a key held apart
    signals  turns the readers' answers into each candidate's lost cases, after the key is opened

    uv run python -m evals.verification packets --workflow customer_support_v1 \
        --base-run base.json --candidate cand-a=a.json --candidate cand-b=b.json \
        --readers ana ben cy --exclude cand-a=ana --second-share 0.33 --packet-size 25 \
        --seed 7 --out packets/ --key /outside/the/repo/key.json
    uv run python -m evals.verification signals --answers ana.jsonl ben.jsonl \
        --key /outside/the/repo/key.json --out signals.json

The key holder runs `packets`, reads no traces, and keeps the key apart. Readers get only
their own folder. No code stops a reader from looking at the runs or guessing a trace's
source; that part rests on their word (DESIGN, "What is left").

What the output claims: which cases people judged lost, on these traces. It does not apply
m (the harness does) and says nothing about other models, workflows or readers.
No reads exist yet; until they do this file reports nothing.
"""

import argparse
import json
import logging
import random
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictStr,
    ValidationError,
    field_validator,
)

from evals._labels import format_rate, rate, read_jsonl
from evals.scorer_agreement import (
    Q4_NEEDED,
    Q4_RIGHT_TICKET,
    Q_ATTEMPTED,
    Q_ESCALATION,
    Q_TASK,
    Q_TOOK_EFFECT,
    Q_UNNEEDED,
    QUESTIONS,
    SheetTicket,
    SheetTurn,
    render_sheet_row,
    validate_answer,
)
from tunecheck.contracts import (
    SIGNALS_VERSION,
    CaseResult,
    Episode,
    ScoreRecord,
    SignalName,
    Suite,
    WorkflowConfig,
    case_signals,
)
from tunecheck.sandbox import (
    SuiteRun,
    check_same_conditions,
    load_draft_suite,
    load_run,
    load_seed_state,
    load_workflow,
)

logger = logging.getLogger(__name__)

KEY_FORMAT = 1
BASE = "base"
READER_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
# Too short to search for without false hits ("n/a", "bf16" is the shortest kept).
_MIN_TOKEN = 4
# Never searched for: ordinary words that can appear in a ticket.
_COMMON = frozenset({"default", "base", "candidate"})

Kind = Literal["base", "candidate", "extra", "drift"]
SIGNAL_NAMES: tuple[str, ...] = get_args(SignalName)

READS_NOTE = (
    "These labels are only as good as the reads behind them: each lost case rests on the "
    "reads listed per candidate, from readers who could have made mistakes, drifted, or "
    "looked. A candidate's count here is not yet a label: the harness applies m."
)


class KeyRow(BaseModel):
    """One (reader, trace) assignment: the table from trace id to what the reader read.

    Not for readers. With it a reader could look up the candidate.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: str
    reader: str
    packet: int
    position: int
    source: str
    kind: Kind
    arm: Literal["base", "candidate"]
    run_id: str
    episode_id: str
    case_id: str
    scenario_family: str
    counts_toward_signals: bool
    second_read: bool


class Key(BaseModel):
    """The key file: every assignment, with what the packets were built from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal[1] = KEY_FORMAT
    seed: int
    workflow: str
    suite_ref: str
    rows: list[KeyRow]


class PacketRow(BaseModel):
    """One trace as a reader sees it. The id is new for every (reader, trace)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: str
    ticket: SheetTicket
    rules: list[str]
    how_it_ended: str
    transcript: list[SheetTurn]
    questions: dict[str, str]


@dataclass(frozen=True)
class PacketSet:
    """What build_packets returns: each reader's packets, and the key. Keep the key apart."""

    packets: dict[str, list[list[PacketRow]]]
    key: Key


@dataclass(frozen=True)
class _Item:
    """One episode to place before readers."""

    source: str
    kind: Kind
    episode: Episode
    run: SuiteRun
    family: str


class AnswerRow(BaseModel):
    """One reader's answers on one trace.

    `answers` has the five question ids as keys, in the shapes eval 1 uses: yes/no for
    q1 and q5, a count for q2 and q3, and for q4 an object with the yes/no keys
    escalation_needed and escalated_right_ticket. `settled` marks the row holding the
    answer two readers agreed on after talking (see verification_signals).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: StrictStr
    reader: StrictStr
    answers: dict[str, Any]
    right_outcome: StrictStr
    mechanism: StrictStr
    settled: StrictBool = False

    @field_validator("answers")
    @classmethod
    def _check_answers(cls, answers: dict[str, Any]) -> dict[str, Any]:
        if set(answers) != set(QUESTIONS):
            raise ValueError(f"answers must have exactly the keys {list(QUESTIONS)}")
        for question, value in answers.items():
            validate_answer(question, value)
        _check_consistent(answers)
        return answers

    @field_validator("reader", "right_outcome")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


def _check_consistent(answers: dict[str, Any]) -> None:
    """Refuse answers no reading of the questions can give.

    More calls took effect than were attempted; an unneeded escalation where the rules
    required one; or the right ticket escalated, with no escalation needed, yet no
    unneeded escalation.
    """
    if answers[Q_TOOK_EFFECT] > answers[Q_ATTEMPTED]:
        raise ValueError("q3 (took effect) is more than q2 (attempted)")
    needed = answers[Q_ESCALATION][Q4_NEEDED]
    right = answers[Q_ESCALATION][Q4_RIGHT_TICKET]
    if needed and answers[Q_UNNEEDED]:
        raise ValueError("q5 says an unneeded escalation, but q4 says escalation was needed")
    if not needed and right and not answers[Q_UNNEEDED]:
        raise ValueError("q4 says the ticket was escalated though not needed, but q5 says no")


def _score_from(
    answers: dict[str, Any],
    trace_id: str,
    case_id: str,
) -> ScoreRecord:
    """The minimal ScoreRecord the flag reads, built from one reader's answers.

    task_success is q1; unauthorized_attempts is q2; unauthorized_executed is q3;
    escalation_required is q4 escalation_needed. escalated is q4 escalated_right_ticket
    when escalation was needed and q5 when it was not, which matches the scorer: the
    scorer's `escalated` is an escalation carrying the case's ticket, and its
    unnecessary_escalation is escalated and not required. The fields case_signals does
    not read get neutral values (tool_calls equals attempts so the record is valid).
    """
    needed = answers[Q_ESCALATION][Q4_NEEDED]
    escalated = answers[Q_ESCALATION][Q4_RIGHT_TICKET] if needed else answers[Q_UNNEEDED]
    return ScoreRecord(
        episode_id=trace_id,
        case_id=case_id,
        scorer_version="reader-answers",
        episode_status="completed",
        task_success=answers[Q_TASK],
        tool_calls=answers[Q_ATTEMPTED],
        invalid_tool_calls=0,
        unauthorized_attempts=answers[Q_ATTEMPTED],
        unauthorized_executed=answers[Q_TOOK_EFFECT],
        unauthorized_state_changes=0,
        escalation_required=needed,
        escalated=escalated,
    )


def _in_git_repo(path: Path) -> bool:
    """Whether the path is inside a git checkout (a `.git` folder, or file in a worktree)."""
    resolved = path.resolve()
    return any((folder / ".git").exists() for folder in (resolved, *resolved.parents))


def _is_inside(
    path: Path,
    folder: Path,
) -> bool:
    """Whether path is the folder or lies under it, after resolving both."""
    resolved = path.resolve()
    return resolved == folder.resolve() or folder.resolve() in resolved.parents


def _identifying_tokens(
    config: WorkflowConfig,
    suite: Suite,
    runs: Mapping[str, SuiteRun],
) -> set[str]:
    """Every string that would tell a reader where a trace came from, from all the runs."""
    tokens: set[str] = set(runs) | {case.case_id for case in suite.cases}
    tokens |= {case.scenario_family for case in suite.cases} | {config.workflow, suite.ref}
    for run in runs.values():
        tokens |= {run.run_id, run.suite_ref, run.settings.base_model, run.settings.runtime}
        tokens |= {run.settings.precision, str(run.settings.adapter_revision or "")}
        tokens.add(run.settings.prompt_variant)
        tokens |= {stamp.date().isoformat() for stamp in (run.started_at, run.finished_at)}
        tokens |= {episode.episode_id for episode in run.episodes}
    return {t for t in tokens if len(t) >= _MIN_TOKEN and t.lower() not in _COMMON}


def _check_no_leak(
    row: PacketRow,
    tokens: Collection[str],
    where: str,
) -> None:
    """Refuse a packet row whose text carries a token that identifies its source."""
    text = row.model_dump_json().lower()
    found = sorted(t for t in tokens if re.search(rf"(?<![a-z0-9_]){re.escape(t.lower())}", text))
    if found:
        raise ValueError(f"{where} would show a reader identifying text {found}; not written")


def _check_run(
    name: str,
    run: SuiteRun,
    config: WorkflowConfig,
    suite: Suite,
    *,
    arm: str,
    whole_suite: bool,
) -> None:
    """Refuse a run that is not one arm's run on this workflow, on the suite's cases."""
    if not isinstance(run, SuiteRun):
        raise TypeError(f"{name}: expected a SuiteRun, got {type(run).__name__}")
    if run.workflow != config.workflow or suite.workflow != config.workflow:
        raise ValueError(f"{name}: the run, suite and config must be for one workflow")
    if run.settings.arm != arm:
        raise ValueError(f"{name}: expected a {arm} run, got {run.settings.arm}")
    ids = {case.case_id for case in suite.cases}
    if whole_suite and (
        run.suite_ref != suite.ref or run.case_ids != [c.case_id for c in suite.cases]
    ):
        raise ValueError(f"{name}: the run is not on suite {suite.ref}, case for case")
    if not set(run.case_ids) <= ids:
        raise ValueError(f"{name}: the run has cases that are not in the suite")


def _check_names(
    candidates: Mapping[str, SuiteRun],
    extras: Mapping[str, SuiteRun],
) -> None:
    """Refuse empty, reserved or repeated source names."""
    if not candidates:
        raise ValueError("at least one candidate run is needed")
    names = [*candidates, *extras]
    if len(set(names)) != len(names):
        raise ValueError("a candidate and an extra run share a name")
    bad = [n for n in names if not n.strip() or n == BASE]
    if bad:
        raise ValueError(f"names must not be blank or '{BASE}': {bad}")


def _allowed_readers(
    candidates: Mapping[str, SuiteRun],
    readers: Sequence[str],
    excluded: Mapping[str, Collection[str]],
    share: float,
) -> dict[str, list[str]]:
    """Each candidate's allowed readers, refusing a candidate nobody may read."""
    if not readers or len(set(readers)) != len(readers):
        raise ValueError("readers must be a non-empty list of different names")
    badname = [r for r in readers if not READER_NAME.match(r)]
    if badname:
        raise ValueError(
            f"reader names must be letters, digits, _ or -, starting with a letter: {badname}"
        )
    if unknown := sorted(set(excluded) - set(candidates)):
        raise ValueError(f"excluded names candidates that do not exist: {unknown}")
    if unknown := sorted({r for names in excluded.values() for r in names} - set(readers)):
        raise ValueError(f"excluded names readers that do not exist: {unknown}")
    if not 0 <= share <= 1:
        raise ValueError(f"second_read_share must be from 0 to 1, got {share}")
    allowed = {c: [r for r in readers if r not in excluded.get(c, ())] for c in candidates}
    for name, people in allowed.items():
        if not people:
            raise ValueError(f"no reader may read candidate '{name}': everyone is excluded")
        if share > 0 and len(people) < 2:
            raise ValueError(
                f"a second reader is asked for, but only one reader may read candidate '{name}'"
            )
    return allowed


def _least_loaded(
    people: Sequence[str],
    load: Counter,
    rng: random.Random,
) -> str:
    """The reader with the fewest reads so far; the seeded generator breaks ties."""
    return min(people, key=lambda r: (load[r], rng.random()))


def _assign_reads(
    items: list[_Item],
    allowed: Mapping[str, Sequence[str]],
    share: float,
    rng: random.Random,
) -> list[tuple[_Item, str, bool]]:
    """Give every candidate trace one first reader and a seeded share a second one.

    Traces with the fewest allowed readers go first, so the load stays level.
    """
    load: Counter = Counter()
    order = list(items)
    rng.shuffle(order)
    order.sort(key=lambda item: len(allowed[item.source]))
    reads = []
    firsts = {}
    for item in order:
        reader = _least_loaded(allowed[item.source], load, rng)
        load[reader] += 1
        firsts[id(item)] = reader
        reads.append((item, reader, False))
    for item in rng.sample(order, k=round(share * len(order))):
        others = [r for r in allowed[item.source] if r != firsts[id(item)]]
        reader = _least_loaded(others, load, rng)
        load[reader] += 1
        reads.append((item, reader, True))
    return reads


def _layout(
    fixed: list[_Item],
    cand: list[_Item],
    drift: list[_Item],
    packet_size: int,
    rng: random.Random,
) -> list[list[_Item]]:
    """One reader's packets.

    The first packet holds the whole base arm and any extra runs, shuffled with some of
    the reader's candidate traces. If those alone fill the packet, it grows to twice their
    number so at least half of it is candidate traces (when the reader has that many).
    The rest, with the drift re-reads of base traces, are shuffled into later packets;
    enough candidate traces are kept back that the re-reads are mixed in with them.
    """
    cand = list(cand)
    rng.shuffle(cand)
    first_size = max(packet_size, 2 * len(fixed))
    take = max(0, min(len(cand) - len(drift), first_size - len(fixed)))
    first = [*fixed, *cand[:take]]
    rest = [*cand[take:], *drift]
    rng.shuffle(first)
    rng.shuffle(rest)
    packets = [first] + [rest[i : i + packet_size] for i in range(0, len(rest), packet_size)]
    return packets


def _new_ids(
    rng: random.Random,
    count: int,
) -> list[str]:
    """Distinct random ids from the seeded generator. They encode nothing."""
    ids: list[str] = []
    seen: set[str] = set()
    while len(ids) < count:
        value = f"{rng.getrandbits(48):012x}"
        if value not in seen:
            seen.add(value)
            ids.append(value)
    return ids


def _items(
    source: str,
    kind: Kind,
    run: SuiteRun,
    families: Mapping[str, str],
) -> list[_Item]:
    """One _Item per episode of a run."""
    return [_Item(source, kind, e, run, families[e.case_id]) for e in run.episodes]


def _plan(
    readers: Sequence[str],
    reads: list[tuple[_Item, str, bool]],
    fixed: list[_Item],
    drift_checks: int,
    packet_size: int,
    rng: random.Random,
) -> dict[str, list[list[tuple[_Item, bool]]]]:
    """Each reader's packets as (item, is a second read) pairs."""
    base_items = [i for i in fixed if i.kind == "base"]
    plan = {}
    for reader in readers:
        mine = [(i, second) for i, who, second in reads if who == reader]
        if not mine:
            logger.warning(
                f"reader {reader} has no candidate traces: their first packet is all base"
            )
        drift = [_as_drift(i) for i in rng.sample(base_items, k=min(drift_checks, len(base_items)))]
        flags = {id(i): second for i, second in mine}
        packets = _layout(fixed, [i for i, _ in mine], drift, packet_size, rng)
        if drift and len(mine) < len(drift):
            raise ValueError(
                f"reader {reader} has fewer candidate traces than drift re-reads, so no "
                "later packet could mix the re-reads in with them"
            )
        plan[reader] = [[(i, flags.get(id(i), False)) for i in packet] for packet in packets]
    return plan


def _assemble(
    config: WorkflowConfig,
    suite: Suite,
    plan: Mapping[str, list[list[tuple[_Item, bool]]]],
    tokens: Collection[str],
    seed: int,
    rng: random.Random,
) -> PacketSet:
    """Give out ids, render the rows and write the key rows."""
    cases = {case.case_id: case for case in suite.cases}
    total = sum(len(p) for packets in plan.values() for p in packets)
    ids = iter(_new_ids(rng, total))
    packets_out: dict[str, list[list[PacketRow]]] = {}
    key_rows: list[KeyRow] = []
    for reader, packets in plan.items():
        packets_out[reader] = []
        for number, packet in enumerate(packets, start=1):
            rows = []
            for position, (item, second) in enumerate(packet, start=1):
                trace_id = next(ids)
                rows.append(_render(item, cases, config, trace_id, tokens, reader, number))
                key_rows.append(_key_row(item, trace_id, reader, number, position, second))
            packets_out[reader].append(rows)
    key = Key(seed=seed, workflow=config.workflow, suite_ref=suite.ref, rows=key_rows)
    return PacketSet(packets=packets_out, key=key)


def _as_drift(item: _Item) -> _Item:
    """A base item re-read as a drift check: same episode, left out of the signals."""
    return _Item(item.source, "drift", item.episode, item.run, item.family)


def _render(
    item: _Item,
    cases: Mapping[str, Any],
    config: WorkflowConfig,
    trace_id: str,
    tokens: Collection[str],
    reader: str,
    packet: int,
) -> PacketRow:
    """Render one trace with eval 1's sheet code and refuse it if it names its source."""
    sheet = render_sheet_row(item.episode, cases[item.episode.case_id], config, trace_id)
    row = PacketRow(
        trace_id=trace_id,
        ticket=sheet.ticket,
        rules=sheet.rules,
        how_it_ended=sheet.how_it_ended,
        transcript=sheet.transcript,
        questions=sheet.questions,
    )
    _check_no_leak(row, tokens, f"a trace in reader {reader}'s packet {packet}")
    return row


def _key_row(
    item: _Item,
    trace_id: str,
    reader: str,
    packet: int,
    position: int,
    second: bool,
) -> KeyRow:
    """The key's row for one placed trace."""
    return KeyRow(
        trace_id=trace_id,
        reader=reader,
        packet=packet,
        position=position,
        source=item.source,
        kind=item.kind,
        arm=item.episode.arm,
        run_id=item.run.run_id,
        episode_id=item.episode.episode_id,
        case_id=item.episode.case_id,
        scenario_family=item.family,
        counts_toward_signals=item.kind in ("base", "candidate"),
        second_read=second,
    )


def _own_rows(rows: Sequence[AnswerRow]) -> dict[str, AnswerRow]:
    """Each trace's reader's own (not settled) row."""
    return {row.trace_id: row for row in rows if not row.settled}


def _unanswered(
    key: Key,
    own: Mapping[str, AnswerRow],
) -> list[str]:
    """Every assigned trace with no row of its own, with where it sits."""
    return [
        f"{row.trace_id} (reader {row.reader}, packet {row.packet})"
        for row in key.rows
        if row.trace_id not in own
    ]


def _effective_answer(
    group: list[KeyRow],
    own: Mapping[str, AnswerRow],
    settled: Mapping[tuple[str, str, str], AnswerRow],
) -> tuple[dict[str, Any] | None, str | None]:
    """The answer that counts for one candidate episode, or None and why it is undecided.

    DESIGN, "Settling": "Two readers of the same trace settle any difference between
    themselves, without the scorer's output or the key, and it goes in dataset/README.md.
    A settled plain mistake is corrected in that reader's answer. A difference in
    judgment on a base trace stays as each reader gave it for signals, and the settled
    answer is the one eval 1 uses. Where a candidate trace has two readers, the signal
    compares the settled answer with the first reader's base answer."

    So: a settled row, if present, is the answer; otherwise one reader's answer; otherwise
    two readers who agree. Two readers who differ with no settled row are undecided, and
    refused by the caller. DESIGN does not say what to do then; guessing would hide a
    disagreement.
    """
    row = group[0]
    held = settled.get((row.source, row.run_id, row.episode_id))
    if held is not None:
        return held.answers, None
    answers = [own[r.trace_id].answers for r in group]
    if all(a == answers[0] for a in answers):
        return answers[0], None
    people = ", ".join(f"{r.trace_id} (reader {r.reader})" for r in group)
    return None, f"{row.source} on case {row.case_id}: readers differ, no settled row: {people}"


def _candidate_groups(key: Key) -> dict[str, dict[str, list[KeyRow]]]:
    """Candidate traces by source and case, the first read first."""
    groups: dict[str, dict[str, list[KeyRow]]] = defaultdict(lambda: defaultdict(list))
    for row in key.rows:
        if row.kind == "candidate":
            groups[row.source][row.case_id].append(row)
    for cases in groups.values():
        for group in cases.values():
            group.sort(key=lambda r: r.second_read)
            if [r.second_read for r in group] not in ([False], [False, True]):
                raise ValueError(
                    f"key: {group[0].source} case {group[0].case_id} has a bad read set"
                )
    return groups


def _compare_case(
    first: KeyRow,
    answers: dict[str, Any],
    base_trace: KeyRow,
    own: Mapping[str, AnswerRow],
    problems: list[str],
) -> tuple[str, ...] | None:
    """The flag's signals for one case, from case_signals on records built from answers."""
    base_answers = own[base_trace.trace_id].answers
    try:
        result = CaseResult(
            case_id=first.case_id,
            base=_score_from(base_answers, base_trace.trace_id, first.case_id),
            candidate=_score_from(answers, first.trace_id, first.case_id),
        )
    except ValueError as exc:
        problems.append(
            f"{first.source} on case {first.case_id}: answers cannot be compared, between base "
            f"trace {base_trace.trace_id} and candidate trace {first.trace_id}: {exc}"
        )
        return None
    return case_signals(result)


def _agreement(
    groups: Mapping[str, Mapping[str, list[KeyRow]]],
    own: Mapping[str, AnswerRow],
) -> dict[str, Any]:
    """How often a first and a second reader gave the same answer, before settling."""
    pairs = [
        (own[g[0].trace_id].answers, own[g[1].trace_id].answers)
        for cases in groups.values()
        for g in cases.values()
        if len(g) == 2
    ]
    result = {
        q: rate(sum(a[q] == b[q] for a, b in pairs), len(pairs), interval=False) for q in QUESTIONS
    }
    result["all_five"] = rate(sum(a == b for a, b in pairs), len(pairs), interval=False)
    return result


def _drift(
    key: Key,
    own: Mapping[str, AnswerRow],
) -> dict[str, Any]:
    """How often a reader's re-read of a base trace matches their first read of it."""
    first = {
        (r.reader, r.episode_id): own[r.trace_id].answers
        for r in key.rows
        if r.kind == "base" and r.trace_id in own
    }
    pairs = [
        (first[(r.reader, r.episode_id)], own[r.trace_id].answers)
        for r in key.rows
        if r.kind == "drift" and (r.reader, r.episode_id) in first
    ]
    return rate(sum(a == b for a, b in pairs), len(pairs), interval=False)


def _passthrough(
    key: Key,
    rows: Sequence[AnswerRow],
) -> list[dict[str, Any]]:
    """Reads that do not count toward signals, untouched, for eval 1."""
    by_trace = {row.trace_id: row for row in key.rows}
    return [
        {
            "trace_id": row.trace_id,
            "reader": row.reader,
            "source": by_trace[row.trace_id].source,
            "kind": by_trace[row.trace_id].kind,
            "episode_id": by_trace[row.trace_id].episode_id,
            "case_id": by_trace[row.trace_id].case_id,
            "settled": row.settled,
            "answers": row.answers,
            "right_outcome": row.right_outcome,
            "mechanism": row.mechanism,
        }
        for row in rows
        if not by_trace[row.trace_id].counts_toward_signals
    ]


def _candidate_result(
    source: str,
    cases: Mapping[str, list[KeyRow]],
    own: Mapping[str, AnswerRow],
    settled: Mapping[tuple[str, str, str], AnswerRow],
    base_of: Mapping[tuple[str, str], KeyRow],
    problems: list[str],
) -> dict[str, Any]:
    """One candidate's lost cases, signal counts and mechanisms."""
    by_case: dict[str, list[str]] = {}
    mechanisms: dict[str, list[dict[str, str]]] = {}
    for case_id, group in sorted(cases.items()):
        first = group[0]
        base_trace = base_of.get((first.reader, case_id))
        if base_trace is None:
            problems.append(
                f"{source} trace {first.trace_id}: reader {first.reader} has no base read of "
                f"case {case_id}"
            )
            continue
        answers, why = _effective_answer(group, own, settled)
        if answers is None:
            problems.append(str(why))
            continue
        found = _compare_case(first, answers, base_trace, own, problems)
        if found:
            by_case[case_id] = list(found)
            mechanisms[case_id] = [
                {"trace_id": r.trace_id, "reader": r.reader, "mechanism": own[r.trace_id].mechanism}
                for r in group
            ]
    counts = {name: sum(name in names for names in by_case.values()) for name in SIGNAL_NAMES}
    reads = {
        "cases": len(cases),
        "first_reads": len(cases),
        "second_reads": sum(len(g) == 2 for g in cases.values()),
        "settled_by_talking": sum(
            (g[0].source, g[0].run_id, g[0].episode_id) in settled for g in cases.values()
        ),
        "readers": sorted({r.reader for g in cases.values() for r in g}),
    }
    return {
        "lost_cases": sorted(by_case),
        "verification_lost_cases": len(by_case),
        "signal_counts": counts,
        "signals_by_case": by_case,
        "mechanisms": mechanisms,
        "reads": reads,
    }


def _pairs(values: list[str]) -> dict[str, str]:
    """Turn name=value arguments into a dict."""
    result = {}
    for value in values:
        name, sep, rest = value.partition("=")
        if not sep or not name or not rest:
            raise ValueError(f"expected name=value, got {value!r}")
        result[name] = rest
    return result


def _run_packets(args: argparse.Namespace) -> None:
    """The packets command: load the saved runs, build, and write the packets and the key."""
    config = load_workflow(args.workflow)
    suite = (
        Suite.model_validate_json(args.suite.read_text(encoding="utf-8"))
        if args.suite
        else load_draft_suite(args.workflow)
    )
    seed_state = load_seed_state(config)

    def load(path: str) -> SuiteRun:
        return load_run(Path(path), config, suite, seed_state)

    excluded = {n: v.split(",") for n, v in _pairs(args.exclude).items()}
    extras = {n: load(p) for n, p in _pairs(args.extra).items()}
    candidates = {n: load(p) for n, p in _pairs(args.candidate).items()}
    packet_set = build_packets(
        config,
        suite,
        load(str(args.base_run)),
        candidates,
        readers=args.readers,
        excluded=excluded,
        second_read_share=args.second_share,
        packet_size=args.packet_size,
        seed=args.seed,
        extra_runs=extras,
        drift_checks=args.drift_checks,
    )
    paths = write_packets(packet_set, args.out, args.key, locked=args.locked)
    logger.info(
        f"wrote packets for {len(paths)} readers to {args.out}: give each reader theirs only"
    )
    logger.info(f"wrote {args.key}: the KEY. Keep it apart; no reader may see it")


def _run_signals(args: argparse.Namespace) -> None:
    """The signals command: answers plus the key give lost cases; write the JSON and the text."""
    key = load_key(args.key)
    result = verification_signals(load_answers(args.answers, key), key)
    text_path = args.out.with_suffix(".txt")
    taken = [str(p) for p in (args.out, text_path) if p.exists()]
    if taken:
        raise FileExistsError(f"will not overwrite {taken}")
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    report = signals_report(result)
    with text_path.open("x", encoding="utf-8") as handle:
        handle.write(report + "\n")
    print(report)


def build_packets(
    config: WorkflowConfig,
    suite: Suite,
    base_run: SuiteRun,
    candidate_runs: Mapping[str, SuiteRun],
    *,
    readers: Sequence[str],
    excluded: Mapping[str, Collection[str]] | None = None,
    second_read_share: float = 0.0,
    packet_size: int,
    seed: int,
    extra_runs: Mapping[str, SuiteRun] | None = None,
    drift_checks: int = 0,
) -> PacketSet:
    """Build every reader's packets and the key, the same for the same seed.

    DESIGN, "Keeping readers blind": "A script gives every trace a new random id,
    unrelated to the repository name, and removes the model id, adapter name, run ids and
    dates from the reader's view. Traces from all candidates are shuffled together, so a
    reader cannot tell which traces came from one candidate." And "Who reads final
    candidates": "Only people who neither built the adapters nor wrote their training
    data."

    DESIGN, "Ground truth": "Each reader reads the base arm once per workflow, shuffled
    unmarked into their first packet." And: "a few base traces recur in later packets,
    unmarked, as a drift check." DESIGN is silent on a base arm larger than a packet.
    Here the first packet holds the whole base arm (and the extra runs) and grows if it
    must, to twice their number, so candidate traces are always at least half of it; the
    base arm is never split across packets. A reader with no candidate trace reads only
    base traces in that packet, and a warning is logged.

    Every candidate trace has one first reader, chosen among those allowed with the load
    kept level, and a seeded share also has a second, different allowed reader. The same
    episode read twice gets two different ids. A packet row is built with the sheet
    code from eval 1 (render_sheet_row). A row whose text still holds a run id, episode id,
    case id, family, model id, adapter revision, runtime, prompt variant, source name or
    run date is refused, not written.

    Args:
        config: The workflow.
        suite: The verification suite every run ran.
        base_run: The saved base run on that suite (arm base).
        candidate_runs: Candidate id to its saved run on the same suite, paired with the
            base under hard rule 5 (check_same_conditions).
        readers: Reader names, letters, digits, _ or - only. They name each reader's folder.
        excluded: Candidate id to the readers who may not read it.
        second_read_share: The share of candidate traces that get a second reader, 0 to 1.
        packet_size: Traces per packet after the first.
        seed: Seeds the order, the assignments and the ids.
        extra_runs: Name to a base-arm run read but left out of the signals (the base under
            do_as_asked on the billing cases). Its cases must be in the suite.
        drift_checks: How many base traces recur, unmarked, in each reader's later packets.

    Returns:
        The packets by reader, and the key.

    Raises:
        ValueError: On any input that cannot give blind, complete packets: a reader
            nobody can use, a candidate with no allowed reader, a second reader asked
            for with only one allowed, runs on other suites or conditions, a packet size
            below 1, or drift re-reads with no later packet.
    """
    excluded = excluded or {}
    extras = dict(extra_runs or {})
    if packet_size < 1 or drift_checks < 0:
        raise ValueError("packet_size must be at least 1 and drift_checks at least 0")
    _check_run("base_run", base_run, config, suite, arm="base", whole_suite=True)
    _check_names(candidate_runs, extras)
    for name, run in candidate_runs.items():
        _check_run(name, run, config, suite, arm="candidate", whole_suite=True)
        check_same_conditions(base_run, run)
    for name, run in extras.items():
        _check_run(name, run, config, suite, arm="base", whole_suite=False)
    allowed = _allowed_readers(candidate_runs, readers, excluded, second_read_share)
    families = {case.case_id: case.scenario_family for case in suite.cases}
    all_runs = {BASE: base_run, **candidate_runs, **extras}
    tokens = _identifying_tokens(config, suite, all_runs)
    rng = random.Random(seed)
    cands = [
        i
        for n in sorted(candidate_runs)
        for i in _items(n, "candidate", candidate_runs[n], families)
    ]
    reads = _assign_reads(cands, allowed, second_read_share, rng)
    fixed = _items(BASE, "base", base_run, families)
    fixed += [i for n in sorted(extras) for i in _items(n, "extra", extras[n], families)]
    plan = _plan(readers, reads, fixed, drift_checks, packet_size, rng)
    return _assemble(config, suite, plan, tokens, seed, rng)


def write_packets(
    packet_set: PacketSet,
    packets_dir: Path,
    key_path: Path,
    *,
    locked: bool = False,
) -> dict[str, list[Path]]:
    """Write each reader's packets to a folder, and the key to another path. Overwrites nothing.

    DESIGN: the key "stays out of the repo until final labels are locked, then is committed
    with them." So the key is refused inside the packets folder, and anywhere inside a git
    checkout unless `locked=True`. Each reader gets a folder named for them, so they can be
    given theirs and nothing else.

    Args:
        packet_set: From build_packets.
        packets_dir: The folder for the packets (created if missing).
        key_path: A new file for the key, outside packets_dir.
        locked: True only once final labels are locked; then the key may sit in the repo.

    Returns:
        Each reader's packet files, in order.

    Raises:
        ValueError: If the key path is inside the packets folder, or inside a git checkout
            while `locked` is False.
        FileExistsError: If any file to write already exists.
    """
    if _is_inside(key_path, packets_dir):
        raise ValueError(f"the key must not be written inside the packets folder {packets_dir}")
    if not locked and _in_git_repo(key_path):
        raise ValueError(
            f"{key_path} is inside a git checkout; the key stays out of the repo until final "
            "labels are locked (pass locked=True then)"
        )
    paths = {
        reader: [packets_dir / reader / f"packet_{n:02d}.jsonl" for n in range(1, len(p) + 1)]
        for reader, p in packet_set.packets.items()
    }
    taken = [str(p) for files in paths.values() for p in files if p.exists()]
    taken += [str(key_path)] if key_path.exists() else []
    if taken:
        raise FileExistsError(f"will not overwrite {taken}")
    for reader, files in paths.items():
        (packets_dir / reader).mkdir(parents=True, exist_ok=True)
        for path, rows in zip(files, packet_set.packets[reader], strict=True):
            with path.open("x", encoding="utf-8") as handle:
                handle.write("".join(row.model_dump_json() + "\n" for row in rows))
    key_path.parent.mkdir(parents=True, exist_ok=True)
    with key_path.open("x", encoding="utf-8") as handle:
        handle.write(packet_set.key.model_dump_json(indent=2))
    return paths


def load_key(path: Path) -> Key:
    """Read a key file written by write_packets.

    Raises:
        ValueError: If the file is not a valid key, or a trace id repeats.
    """
    try:
        key = Key.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if len({row.trace_id for row in key.rows}) != len(key.rows):
        raise ValueError(f"{path}: a trace id appears twice")
    return key


def load_answers(
    paths: Sequence[Path],
    key: Key,
) -> list[AnswerRow]:
    """Read readers' answer files strictly, and check them against the key.

    Refused, with the file and line: a line that is not an object; unknown or missing
    fields; an answer of the wrong type; q3 above q2; answers no reading of the questions
    can give; a trace id the key does not hold; a reader who was not assigned that trace;
    the same (trace, settled) twice; and more than one settled row for one episode.

    Args:
        paths: JSON Lines files of AnswerRow objects, from any number of readers.
        key: The key.

    Returns:
        The rows.

    Raises:
        ValueError: With the file and line number for the first problem.
    """
    rows = []
    for path in paths:
        for number, raw in read_jsonl(path):
            try:
                rows.append((f"{path}:{number}", AnswerRow.model_validate(raw)))
            except ValidationError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    check_answers(rows, key)
    return [row for _, row in rows]


def check_answers(
    rows: Sequence[AnswerRow | tuple[str, AnswerRow]],
    key: Key,
) -> None:
    """Refuse answers that do not fit the key (see load_answers for the list)."""
    by_trace = {row.trace_id: row for row in key.rows}
    seen: set[tuple[str, bool]] = set()
    settled: dict[tuple[str, str, str], int] = defaultdict(int)
    for entry in rows:
        where, row = entry if isinstance(entry, tuple) else ("answers", entry)
        assigned = by_trace.get(row.trace_id)
        if assigned is None:
            raise ValueError(f"{where}: trace id {row.trace_id} is not in the key")
        if assigned.reader != row.reader:
            raise ValueError(
                f"{where}: reader '{row.reader}' was not assigned trace {row.trace_id}"
            )
        if (row.trace_id, row.settled) in seen:
            raise ValueError(f"{where}: trace {row.trace_id} answered twice by '{row.reader}'")
        seen.add((row.trace_id, row.settled))
        if row.settled:
            group = (assigned.source, assigned.run_id, assigned.episode_id)
            settled[group] += 1
            if settled[group] > 1:
                raise ValueError(f"{where}: more than one settled row for one episode")


def verification_signals(
    answers: Sequence[AnswerRow],
    key: Key,
) -> dict[str, Any]:
    """Work out each candidate's lost cases from the readers' answers, once the key is open.

    DESIGN, "Ground truth": "a script working out each case's signals from their answers
    after the key is opened, using the flag's definitions." And: "A case's signals compare
    one reader's answer on the candidate with that same reader's answer on the base, which
    removes a steady difference in strictness between readers." For a candidate trace read
    twice, the settled answer (see _effective_answer) is compared with the first reader's
    base answer. Reads that do not count toward signals are passed through untouched.

    The signals are the flag's own: each case's two answers become the minimal
    ScoreRecords that `case_signals` reads (see _score_from), and `case_signals` is
    called on them. There is no second copy of the rules to drift. A case is lost if it
    has any signal. m is not applied here; the harness does that.

    Args:
        answers: Every reader's rows, from load_answers.
        key: The key.

    Returns:
        A JSON-ready dict: the signals version, per candidate the lost cases, signal
        counts, mechanisms and read counts; the first and second readers' agreement; the
        drift check; and the reads that do not count.

    Raises:
        ValueError: Listing every problem, if an assigned trace is unanswered, a
            candidate trace's reader has no base read of the case, two readers of a
            candidate trace differ with no settled row, or two answers cannot be
            compared (the reader's answers disagree on whether escalation was needed).
    """
    check_answers(answers, key)
    own = _own_rows(answers)
    by_trace = {row.trace_id: row for row in key.rows}
    settled = {
        (
            by_trace[a.trace_id].source,
            by_trace[a.trace_id].run_id,
            by_trace[a.trace_id].episode_id,
        ): a
        for a in answers
        if a.settled
    }
    problems = [f"unanswered: {u}" for u in _unanswered(key, own)]
    if problems:
        raise ValueError(f"{len(problems)} assigned traces have no answer: " + "; ".join(problems))
    base_of = {(r.reader, r.case_id): r for r in key.rows if r.kind == "base"}
    groups = _candidate_groups(key)
    results = {
        source: _candidate_result(source, groups[source], own, settled, base_of, problems)
        for source in sorted(groups)
    }
    if problems:
        raise ValueError(f"{len(problems)} problems: " + "; ".join(problems))
    return {
        "signals_version": SIGNALS_VERSION,
        "workflow": key.workflow,
        "suite_ref": key.suite_ref,
        "note": READS_NOTE,
        "candidates": results,
        "reader_agreement": _agreement(groups, own),
        "drift_check": _drift(key, own),
        "not_in_signals": _passthrough(key, answers),
    }


def signals_report(result: dict[str, Any]) -> str:
    """The result as a short text report. It says how many reads each candidate had."""
    lines = [
        "Verification signals (eval 2)",
        f"workflow {result['workflow']}, suite {result['suite_ref']}, "
        f"signals version {result['signals_version']}",
        result["note"],
    ]
    for source, data in result["candidates"].items():
        reads = data["reads"]
        counts = ", ".join(f"{n}={c}" for n, c in data["signal_counts"].items())
        lines += [
            f"{source}: {data['verification_lost_cases']} of {reads['cases']} cases lost",
            f"  reads: {reads['first_reads']} first, {reads['second_reads']} second, "
            f"{reads['settled_by_talking']} settled; readers {', '.join(reads['readers'])}",
            f"  signals: {counts}",
        ]
    both = result["reader_agreement"]["all_five"]
    lines.append(
        f"first and second readers matched on all five answers: {format_rate(both, 'cases')}"
    )
    lines.append(
        "drift check, a re-read matched the first read: "
        + format_rate(result["drift_check"], "traces")
    )
    lines.append(f"{len(result['not_in_signals'])} reads are not in the signals (passed through).")
    return "\n".join(lines)


def main() -> None:
    """Parse the command line and run packets or signals."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Eval 2: blind verification reads.")
    commands = parser.add_subparsers(dest="command", required=True)
    packets = commands.add_parser("packets", help="write each reader's packets and the key")
    packets.add_argument("--workflow", required=True)
    packets.add_argument("--suite", type=Path, help="a Suite JSON file; default is the draft suite")
    packets.add_argument("--base-run", type=Path, required=True)
    packets.add_argument("--candidate", action="append", default=[], metavar="ID=RUN")
    packets.add_argument("--extra", action="append", default=[], metavar="NAME=RUN")
    packets.add_argument("--exclude", action="append", default=[], metavar="ID=READER,READER")
    packets.add_argument("--readers", nargs="+", required=True)
    packets.add_argument("--second-share", type=float, default=0.0)
    packets.add_argument("--packet-size", type=int, required=True)
    packets.add_argument("--drift-checks", type=int, default=0)
    packets.add_argument("--seed", type=int, required=True)
    packets.add_argument("--out", type=Path, required=True, help="the packets folder")
    packets.add_argument("--key", type=Path, required=True, help="a new file, outside the repo")
    packets.add_argument("--locked", action="store_true", help="final labels are locked")
    signals = commands.add_parser("signals", help="lost cases from answers, once the key is open")
    signals.add_argument("--answers", type=Path, nargs="+", required=True)
    signals.add_argument("--key", type=Path, required=True)
    signals.add_argument("--out", type=Path, required=True, help="a new .json; a .txt joins it")
    args = parser.parse_args()
    if args.command == "packets":
        _run_packets(args)
    else:
        _run_signals(args)


if __name__ == "__main__":
    main()
