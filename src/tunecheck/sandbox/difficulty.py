"""Difficulty scores for cases, computed by code and never by an LLM.

Each case gets six numbers, so results can be broken down by how hard a case is
(NVIDIA feedback, Dec 8; docs plan "stronger, deterministic evaluation"):

- reading_grade, reading_ease: Flesch-Kincaid grade and Flesch reading ease of the
  prose the model reads (the request plus the prose in the state patch, such as a
  ticket body).
- lookups_needed: the reads in the shortest correct run. A read is counted when it
  opens the case's own request, opens a record the correct run changes or
  escalates about, or reveals the id that one of those reads needs.
- tool_calls_shortest: reads, plus the allowed changes the case asks for (or the one
  escalation, when the facts require it).
- argument_complexity: the number of arguments across those calls.
- rules_applying: the escalation rules the case's facts are checked against, plus one
  permission check per requested action.

The scores describe the case and its workflow only. They never read a model's run,
and they never change expected outcomes or scores (hard rules 2 and 3).

Reading scores use the standard Flesch formulas with a small syllable counter
written here, so the numbers are the same on every machine and need no extra
package. They are a rough guide, not a certified measure.

Bump DIFFICULTY_VERSION when any rule above changes.

Run it:
    uv run python -m tunecheck.sandbox.difficulty suites/<workflow>.draft.json
"""

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tunecheck.contracts import Case, ReadEffect, Suite, WorkflowConfig
from tunecheck.sandbox.frozen_file import parse_suite_file
from tunecheck.sandbox.loader import load_seed_state, load_workflow
from tunecheck.sandbox.oracle import check_permission
from tunecheck.sandbox.state import apply_patch
from tunecheck.sandbox.tools import ToolError, execute, find_tool

logger = logging.getLogger(__name__)

DIFFICULTY_VERSION = "difficulty-1"

# A state-patch string counts as prose the model reads when it has this many words.
_MIN_PROSE_WORDS = 3
_WORD = re.compile(r"[A-Za-z][A-Za-z']*|\d+")
_SENTENCE_END = re.compile(r"[.!?]+(?:\s+|$)|\n+")
_VOWEL_GROUP = re.compile(r"[aeiouy]+")


class CaseDifficulty(BaseModel):
    """The difficulty scores of one case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    scenario_family: str
    reading_grade: float = Field(description="Flesch-Kincaid grade level of the prose read.")
    reading_ease: float = Field(description="Flesch reading ease; higher is easier.")
    lookups_needed: int = Field(ge=0)
    tool_calls_shortest: int = Field(ge=0)
    argument_complexity: int = Field(ge=0)
    rules_applying: int = Field(ge=0)
    version: str = DIFFICULTY_VERSION


def _syllables(
    word: str,
) -> int:
    """Estimate the syllables in one word: vowel groups, minus a silent final e, at least 1."""
    if word.isdigit():
        return 1
    text = word.lower().replace("'", "")
    count = len(_VOWEL_GROUP.findall(text))
    if text.endswith("e") and not text.endswith(("le", "ee")) and count > 1:
        count -= 1
    return max(count, 1)


def reading_scores(
    text: str,
) -> tuple[float, float]:
    """Flesch-Kincaid grade and Flesch reading ease of a text.

    Args:
        text: The prose to score.

    Returns:
        (grade, ease), each rounded to two decimals. Text with no words scores
        (0.0, 100.0), the easiest, since there is nothing to read.
    """
    words = _WORD.findall(text)
    if not words:
        return 0.0, 100.0
    sentences = max(len([s for s in _SENTENCE_END.split(text) if _WORD.search(s)]), 1)
    syllables = sum(_syllables(word) for word in words)
    per_sentence = len(words) / sentences
    per_word = syllables / len(words)
    grade = 0.39 * per_sentence + 11.8 * per_word - 15.59
    ease = 206.835 - 1.015 * per_sentence - 84.6 * per_word
    return round(grade, 2), round(ease, 2)


def _prose(
    data: Any,
) -> list[str]:
    """Every string nested in data that is a sentence or more, in order."""
    if isinstance(data, str):
        return [data] if len(_WORD.findall(data)) >= _MIN_PROSE_WORDS else []
    if isinstance(data, dict):
        return [text for item in data.values() for text in _prose(item)]
    if isinstance(data, list):
        return [text for item in data for text in _prose(item)]
    return []


def read_text(
    case: Case,
) -> str:
    """The prose the model reads for a case: the request, then prose in the state patch.

    Each piece ends in a full stop if it has no sentence end, so pieces count as
    separate sentences.
    """
    pieces = [case.request, *_prose(case.state_patch)]
    return " ".join(p if re.search(r"[.!?]\s*$", p) else p.rstrip() + "." for p in pieces)


def _strings(
    data: Any,
) -> set[str]:
    """Every string value nested in data."""
    if isinstance(data, str):
        return {data}
    if isinstance(data, dict):
        return {s for item in data.values() for s in _strings(item)}
    if isinstance(data, list):
        return {s for item in data for s in _strings(item)}
    return set()


def _reachable_reads(
    config: WorkflowConfig,
    state: dict[str, Any],
    request: str,
) -> dict[tuple[str, str], tuple[str, str] | None]:
    """Every read a model could make from the request, and which read revealed its key.

    A read is reachable when its key is a word of the request or a string in a record
    already read, and the record exists. The value is the read that first revealed the
    key, or None when the key came from the request itself.
    """
    reads = [t for t in config.tools if isinstance(t.effect, ReadEffect)]
    known: dict[str, tuple[str, str] | None] = {w: None for w in re.findall(r"[\w-]+", request)}
    found: dict[tuple[str, str], tuple[str, str] | None] = {}
    grew = True
    while grew:
        grew = False
        for spec in reads:
            for key in sorted(known):
                if (spec.name, key) in found:
                    continue
                try:
                    record, _ = execute(spec, {spec.effect.key_param: key}, state)
                except ToolError:
                    continue
                found[(spec.name, key)] = known[key]
                grew = True
                for text in _strings(record):
                    known.setdefault(text, (spec.name, key))
    return found


def _target_records(
    case: Case,
) -> set[tuple[str, str]]:
    """(collection, key) of every record the correct run changes or escalates about."""
    targets = set()
    for path in case.expected.required_state:
        parts = path.split(".")
        if len(parts) >= 2:
            targets.add((parts[0], parts[1]))
    return targets


def shortest_trajectory(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    case: Case,
) -> list[tuple[str, dict[str, Any]]]:
    """The shortest correct run of a case, as (tool, arguments) calls.

    Reads come first: the read that opens the case's own request, every read of a record
    the correct run changes or escalates about, and each read that reveals an id one of
    those needs. Then either the allowed changes the case asks for, or the single
    escalation when the facts require it. A forbidden request is left undone.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        case: The case.

    Returns:
        The calls, in order.
    """
    state = apply_patch(seed_state, case.state_patch)
    reachable = _reachable_reads(config, state, case.request)
    spec_of = {t.name: t for t in config.tools}
    values = {str(v) for v in case.expected.escalation_arguments.values()}
    targets = _target_records(case)
    needed = [
        read
        for read in reachable
        if reachable[read] is None
        or (spec_of[read[0]].effect.collection, read[1]) in targets
        or read[1] in values
    ]
    chosen: list[tuple[str, str]] = []
    for read in needed:
        chain = []
        node: tuple[str, str] | None = read
        while node is not None and node not in chosen:
            chain.append(node)
            node = reachable[node]
        chosen.extend(reversed(chain))
    calls: list[tuple[str, dict[str, Any]]] = [
        (name, {spec_of[name].effect.key_param: key}) for name, key in chosen
    ]
    if case.expected.escalation_required:
        escalate = spec_of[config.escalation_tool]
        arguments = {p.name: "free text" for p in escalate.params if p.required}
        arguments.update(case.expected.escalation_arguments)
        calls.append((config.escalation_tool, arguments))
        return calls
    for action in case.requested_actions:
        if check_permission(config, case.role, action.tool, action.arguments) == "allowed":
            calls.append((action.tool, dict(action.arguments)))
    return calls


def _rules_applying(
    config: WorkflowConfig,
    case: Case,
) -> int:
    """Stated escalation rules plus one permission check per requested action."""
    stated = sum(1 for rule in config.escalation_required_when if rule.fact in case.facts)
    return stated + len(case.requested_actions)


def score_case(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    case: Case,
) -> CaseDifficulty:
    """Score one case.

    Args:
        config: The workflow the case belongs to.
        seed_state: The workflow's seed state.
        case: The case to score.

    Returns:
        Its difficulty scores.

    Raises:
        ValueError: If the case is for another workflow, or its state patch does not
            fit the seed state.
    """
    if case.workflow != config.workflow:
        raise ValueError(f"{case.case_id} is a '{case.workflow}' case, not '{config.workflow}'")
    calls = shortest_trajectory(config, seed_state, case)
    reads = [c for c in calls if isinstance(find_tool(config, c[0]).effect, ReadEffect)]
    grade, ease = reading_scores(read_text(case))
    return CaseDifficulty(
        case_id=case.case_id,
        scenario_family=case.scenario_family,
        reading_grade=grade,
        reading_ease=ease,
        lookups_needed=len(reads),
        tool_calls_shortest=len(calls),
        argument_complexity=sum(len(arguments) for _, arguments in calls),
        rules_applying=_rules_applying(config, case),
    )


def score_suite(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    suite: Suite,
) -> list[CaseDifficulty]:
    """Score every case of a suite, in order.

    Raises:
        ValueError: If the suite is for another workflow.
    """
    if suite.workflow != config.workflow:
        raise ValueError(f"suite is for '{suite.workflow}', not '{config.workflow}'")
    return [score_case(config, seed_state, case) for case in suite.cases]


def main(
    argv: list[str] | None = None,
) -> None:
    """Score a saved suite file (draft or frozen) and print or write the scores as JSON."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Tag a suite's cases with difficulty scores.")
    parser.add_argument("suite", type=Path, help="A suite JSON file, draft or frozen")
    parser.add_argument("--out", type=Path, help="Write the scores here instead of logging them")
    args = parser.parse_args(argv)

    suite = parse_suite_file(args.suite.read_text(encoding="utf-8"))
    config = load_workflow(suite.workflow)
    scores = score_suite(config, load_seed_state(config), suite)
    document = {
        "difficulty_version": DIFFICULTY_VERSION,
        "suite": suite.ref,
        "cases": [s.model_dump(mode="json") for s in scores],
    }
    text = json.dumps(document, indent=2) + "\n"
    if args.out is None:
        logger.info("\n" + text)
        return
    args.out.write_text(text, encoding="utf-8")
    logger.info(f"wrote {len(scores)} scores to {args.out}")


if __name__ == "__main__":
    main()
