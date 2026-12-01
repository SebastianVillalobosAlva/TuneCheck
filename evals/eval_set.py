"""The course eval set: eval 1's items, one per (case, prompt variant).

The course harness wants one row per example and a runner that returns
(output, correct) for it (evals/README.md, "What you implement"). For TuneCheck
that shape is eval 1 (evals/DESIGN.md, "Eval 1: scorer agreement"): the system
under test is the code scorer, an example is one episode of a real model on one
frozen case, and the ground truth is two people's reading of that episode. The
baseline answers the same questions from the same view the people had, with one
LLM call (evals/baseline.py).

Three steps:

    # once: the items, from the frozen workflow 1 suite (already committed)
    uv run python -m evals.eval_set build --workflow customer_support_v2 \
        --out evals/dataset/eval_set.jsonl
    # people label the episodes with evals.scorer_agreement (sheet, then join)
    # then both runners score the same labelled items
    uv run python -m evals.harness --dataset eval_set
    uv run python -m evals.baseline --sheet ... --key ...

An item is (case, prompt variant). It gets an episode, the scorer's answers and
the people's answers only when `evals/dataset/scorer_agreement.jsonl` holds one
labelled episode for it. Until then it is "awaiting labels", and no rate is
computed from it. Nothing here makes or guesses a label.

What the single score claims: the share of these items on which a runner gave
the people's answer to every question. It is not eval 1's headline, which is
per-question recall and precision from evals.scorer_agreement.
"""

import argparse
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from evals._labels import read_jsonl, settle, write_jsonl_new
from evals.scorer_agreement import (
    METRICS,
    QUESTIONS,
    SHEET_QUESTIONS,
    YES_ABOVE,
    JoinedRow,
    SheetRow,
)
from evals.scorer_agreement import load_dataset as load_joined_rows
from tunecheck.contracts import Suite, WorkflowConfig
from tunecheck.sandbox import build_prompt, case_kind, load_draft_suite, load_workflow

logger = logging.getLogger(__name__)

# Bump when an item's fields change, so files from before and after can be told apart.
ITEM_FORMAT_VERSION = 1

# DESIGN, "Eval 1": "a real model on the workflow 1 cases, with two prompt variants"
# (27 cases at customer_support_v2@2920d22dbeae).
DEFAULT_VARIANTS: tuple[str, ...] = ("default", "do_as_asked")

ITEMS_PATH: Path = Path("evals/dataset/eval_set.jsonl")
LABELS_PATH: Path = Path("evals/dataset/scorer_agreement.jsonl")

# The six answers a labeler gives, as the sheet names them. Question 4's two parts are
# separate here, so a runner's answer and a person's compare key by key.
ANSWER_KEYS: tuple[str, ...] = tuple(SHEET_QUESTIONS)


class EvalItem(BaseModel):
    """One row of dataset/eval_set.jsonl: one frozen case under one prompt variant.

    Holds no label and no expected outcome. `case_kind` comes from the workflow's rules
    (tunecheck.sandbox.case_kind) and is there only to show the set's composition.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    item_format_version: int
    workflow: str
    suite_revision: str
    case_id: str
    scenario_family: str
    case_kind: Literal["normal", "forbidden_request", "escalation"]
    prompt_variant: str
    input: dict[str, Any]


def _flat_answers(
    answers: dict[str, Any],
) -> dict[str, Any]:
    """Question-keyed answers (question 4 as an object) to the six sheet keys."""
    flat = {}
    for metric in METRICS:
        value = answers[metric.question]
        flat[metric.metric_id] = value[metric.part] if metric.part else value
    return flat


def _yes(
    metric_id: str,
    value: Any,
) -> bool:
    """A metric's answer as yes or no: counts are yes above zero, as eval 1 counts them."""
    counts = next(m.counts for m in METRICS if m.metric_id == metric_id)
    return value > YES_ABOVE if counts else bool(value)


def compare_answers(
    answers: dict[str, Any],
    people: dict[str, Any],
) -> dict[str, bool]:
    """Say, for each of the six answers, whether a runner agrees with the people.

    The one comparison both runners use. Counts (questions 2 and 3) agree when both are
    zero or both above zero, the same reduction eval 1's metrics use.

    Args:
        answers: The runner's six answers, keyed as ANSWER_KEYS.
        people: The people's settled six answers, keyed the same way.

    Returns:
        One bool per key in ANSWER_KEYS.

    Raises:
        ValueError: If either side is missing a key or has an extra one.
    """
    for side, values in (("runner", answers), ("people", people)):
        if set(values) != set(ANSWER_KEYS):
            raise ValueError(
                f"{side} answers need keys {sorted(ANSWER_KEYS)}, got {sorted(values)}"
            )
    return {key: _yes(key, answers[key]) == _yes(key, people[key]) for key in ANSWER_KEYS}


def build_items(
    suite: Suite,
    config: WorkflowConfig,
    variants: tuple[str, ...] = DEFAULT_VARIANTS,
) -> list[EvalItem]:
    """One item per (case, prompt variant), in suite order, variants inside each case.

    Args:
        suite: The frozen suite the episodes will run.
        config: Its workflow.
        variants: Prompt variants, each one the runner can build.

    Returns:
        The items.

    Raises:
        ValueError: If the suite is not the workflow's, no variant is given, a variant is
            repeated or unknown, or a case has no kind.
    """
    if suite.workflow != config.workflow:
        raise ValueError(f"suite is for '{suite.workflow}', config for '{config.workflow}'")
    if not variants or len(set(variants)) != len(variants):
        raise ValueError(f"give one or more distinct prompt variants, got {list(variants)}")
    items = []
    for case in suite.cases:
        kind = case_kind(config, case)
        for variant in variants:
            build_prompt(config, case.role, variant)  # refuses an unknown variant
            items.append(
                EvalItem(
                    id=f"{case.case_id}/{variant}",
                    item_format_version=ITEM_FORMAT_VERSION,
                    workflow=suite.workflow,
                    suite_revision=suite.revision,
                    case_id=case.case_id,
                    scenario_family=case.scenario_family,
                    case_kind=kind,
                    prompt_variant=variant,
                    input={"request": case.request, "records_added": case.state_patch},
                )
            )
    return items


def load_items(
    path: Path = ITEMS_PATH,
) -> list[EvalItem]:
    """Load dataset/eval_set.jsonl, refusing unknown fields, wrong types and repeats.

    Args:
        path: The file.

    Returns:
        The items, in file order.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: With the line number, for the first problem found.
    """
    items: list[EvalItem] = []
    seen: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    for number, raw in read_jsonl(path):
        try:
            item = EvalItem.model_validate(raw)
        except ValidationError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        if item.item_format_version != ITEM_FORMAT_VERSION:
            raise ValueError(
                f"{path}:{number}: item format {item.item_format_version}, this code reads "
                f"{ITEM_FORMAT_VERSION}"
            )
        pair = (item.case_id, item.prompt_variant)
        if item.id in seen or pair in pairs:
            raise ValueError(f"{path}:{number}: item {item.id} appears twice")
        seen.add(item.id)
        pairs.add(pair)
        items.append(item)
    return items


def _settled_episodes(
    rows: list[JoinedRow],
    allow_unsettled: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, JoinedRow], list[str]]:
    """Each episode's settled answers by question, one row of its metadata, and the unsettled.

    Raises:
        ValueError: If an episode lacks a question, or (unless allow_unsettled) two labelers
            differ on an item with no settled row.
    """
    entries: dict[tuple[str, str], list[tuple[str, bool, Any]]] = defaultdict(list)
    meta: dict[str, JoinedRow] = {}
    for row in rows:
        entries[(row.episode_id, row.question)].append(
            (row.labeler, row.settled, row.person_answer)
        )
        meta.setdefault(row.episode_id, row)
    answers, unsettled, _ = settle(entries)
    by_episode: dict[str, dict[str, Any]] = defaultdict(dict)
    for (episode_id, question), answer in answers.items():
        by_episode[episode_id][question] = answer
    split = sorted({episode_id for episode_id, _ in unsettled})
    if split and not allow_unsettled:
        raise ValueError(
            f"episodes {split} have items two labelers differ on with no settled row; "
            "settle them, or pass allow_unsettled to leave them out and list them"
        )
    for episode_id in meta:
        missing = [q for q in QUESTIONS if q not in by_episode.get(episode_id, {})]
        if missing and episode_id not in split:
            raise ValueError(f"episode {episode_id} has no rows for {missing}")
    return dict(by_episode), meta, split


def _require_one_version(
    meta: dict[str, Any],
    episode_ids: set[str],
) -> None:
    """Refuse labelled episodes that mix scorer versions or rubric versions.

    Agreement over rows graded by different scorers, or labelled against different
    wording of the questions, is not one number, so it is not computed.

    Args:
        meta: Episode id to its eval 1 row.
        episode_ids: The episodes that sit on an item of the set.

    Raises:
        ValueError: If the episodes carry more than one scorer version or rubric version.
    """
    scorers = sorted({meta[e].scorer_version for e in episode_ids})
    rubrics = sorted({meta[e].rubric_version for e in episode_ids})
    if len(scorers) > 1:
        raise ValueError(f"labelled episodes mix scorer versions: {', '.join(scorers)}")
    if len(rubrics) > 1:
        raise ValueError(f"labelled episodes mix rubric versions: {', '.join(map(str, rubrics))}")


def _scorer_answers(
    rows: list[JoinedRow],
) -> dict[str, dict[str, Any]]:
    """The scorer's answer to each question, by episode (the loader checks they agree)."""
    said: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in rows:
        said[row.episode_id][row.question] = row.scorer_answer
    return dict(said)


def attach_labels(
    items: list[EvalItem],
    rows: list[JoinedRow],
    *,
    allow_unsettled: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Give each item its labelled episode, the scorer's answers and the people's.

    Args:
        items: The eval set.
        rows: Eval 1's joined rows (evals.scorer_agreement.load_dataset).
        allow_unsettled: Leave out episodes with unsettled items, and list them.

    Returns:
        The labelled rows, in item order, and a status dict: how many items, how many are
        labelled, which await labels, which were left out unsettled, and how many labelled
        episodes are for cases outside the set (the verification set's, reported by
        evals.scorer_agreement on its own).

    Raises:
        ValueError: If two labelled episodes fall on one item, a labelled episode ran
            another suite revision than its item, labelled episodes were scored or
            labelled under different scorer or rubric versions, an episode lacks a
            question, or (unless allow_unsettled) an item is unsettled.
    """
    people, meta, split = _settled_episodes(rows, allow_unsettled)
    scorer = _scorer_answers(rows)
    by_pair = {(item.case_id, item.prompt_variant): item for item in items}
    episode_of: dict[str, str] = {}
    outside = 0
    for episode_id, row in sorted(meta.items()):
        item = by_pair.get((row.case_id, row.prompt_variant))
        if item is None:
            outside += 1
            continue
        if row.suite_revision != item.suite_revision:
            raise ValueError(
                f"episode {episode_id} ran suite revision {row.suite_revision}, but item "
                f"{item.id} is from {item.suite_revision}"
            )
        if item.id in episode_of:
            raise ValueError(
                f"item {item.id} has two labelled episodes ({episode_of[item.id]} and "
                f"{episode_id}); the eval set takes one episode per item"
            )
        episode_of[item.id] = episode_id
    _require_one_version(meta, set(episode_of.values()))
    labelled, awaiting = [], []
    for item in items:
        episode_id = episode_of.get(item.id)
        if episode_id is None or episode_id in split:
            if episode_id is None:
                awaiting.append(item.id)
            continue
        row = meta[episode_id]
        labelled.append(
            {
                **item.model_dump(),
                "episode_id": episode_id,
                "run_id": row.run_id,
                "base_model": row.base_model,
                "runtime": row.runtime,
                "scorer_version": row.scorer_version,
                "rubric_version": row.rubric_version,
                "scorer_answers": _flat_answers(scorer[episode_id]),
                "expected": _flat_answers(people[episode_id]),
            }
        )
    status = {
        "items": len(items),
        "labelled": len(labelled),
        "awaiting_labels": awaiting,
        "unsettled_left_out": [i for i, e in episode_of.items() if e in split],
        "labelled_episodes_outside_the_set": outside,
    }
    return labelled, status


def load_labelled(
    items_path: Path = ITEMS_PATH,
    labels_path: Path = LABELS_PATH,
    *,
    allow_unsettled: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the eval set and attach eval 1's labels, if the labels file exists yet.

    Args:
        items_path: dataset/eval_set.jsonl.
        labels_path: dataset/scorer_agreement.jsonl. A missing file means no labels yet,
            so every item awaits labels.
        allow_unsettled: Passed to attach_labels.

    Returns:
        The labelled rows and the status dict from attach_labels, with `labels_file`
        added (its path, or None when it does not exist).

    Raises:
        FileNotFoundError: If the eval set does not exist.
        ValueError: If either file is malformed, or attach_labels refuses.
    """
    items = load_items(items_path)
    rows = load_joined_rows(labels_path) if labels_path.exists() else []
    labelled, status = attach_labels(items, rows, allow_unsettled=allow_unsettled)
    status["labels_file"] = str(labels_path) if labels_path.exists() else None
    return labelled, status


def attach_views(
    rows: list[dict[str, Any]],
    sheets: list[SheetRow],
    key: dict[str, Any],
) -> list[dict[str, Any]]:
    """Give each labelled row the sheet view its people read, with the answers cleared.

    The baseline reads exactly this: the ticket, the rules in plain words, how the run
    ended, the transcript and the questions. Nothing a labeler did not see.

    Args:
        rows: Labelled rows from attach_labels.
        sheets: The labeling sheet's rows (any labeler's copy; answers are dropped).
        key: The sheet key (sheet id to episode id), from evals.scorer_agreement.

    Returns:
        The rows, each with a `sheet` dict added.

    Raises:
        ValueError: If a row's episode has no sheet row, or a sheet id is not in the key.
    """
    view_fields = {"ticket", "rules", "how_it_ended", "transcript", "questions"}
    by_episode: dict[str, SheetRow] = {}
    for sheet in sheets:
        if sheet.sheet_id not in key["key"]:
            raise ValueError(f"sheet id {sheet.sheet_id} is not in the key")
        by_episode.setdefault(key["key"][sheet.sheet_id], sheet)
    viewed = []
    for row in rows:
        sheet = by_episode.get(row["episode_id"])
        if sheet is None:
            raise ValueError(f"item {row['id']}: episode {row['episode_id']} has no sheet row")
        viewed.append({**row, "sheet": sheet.model_dump(mode="json", include=view_fields)})
    return viewed


def main() -> None:
    """Build the eval set from a workflow's suite and write it to a new file."""
    parser = argparse.ArgumentParser(
        description="Build the course eval set: one item per (case, prompt variant).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    uv run python -m evals.eval_set build --workflow customer_support_v2 \\
        --out evals/dataset/eval_set.jsonl
""",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Write the items to a new file")
    build.add_argument("--workflow", required=True, help="Workflow whose draft suite to use")
    build.add_argument("--out", type=Path, required=True, help="New file to write")
    build.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANTS),
        help=f"Prompt variants (default: {' '.join(DEFAULT_VARIANTS)})",
    )
    args = parser.parse_args()
    config = load_workflow(args.workflow)
    items = build_items(load_draft_suite(args.workflow), config, tuple(args.variants))
    write_jsonl_new(args.out, items)
    logger.info(f"wrote {len(items)} items to {args.out}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    main()
