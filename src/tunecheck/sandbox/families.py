"""Keep final scenario families out of dev and calibration across every suite.

Final numbers come from case families never used during development (the
plan's held-out split). A Suite already refuses a final family that one of its
own dev or calibration cases uses, but dev, calibration and final cases will
live in separate suites, and nothing compared them. check_final_families does,
for any set of suites, and check_suites_dir runs it on every suite saved under
suites/, subfolders included, so a clash fails the test suite as soon as it is
committed.

Families are compared within a workflow: two workflows may use the same family
name. Only the dev, calibration and final splits are compared, so any other
split, such as held-out task tickets, is left out.
"""

from collections.abc import Iterable
from pathlib import Path

from tunecheck.contracts import Suite
from tunecheck.sandbox.frozen_file import parse_suite_file
from tunecheck.sandbox.loader import WORKFLOWS_DIR
from tunecheck.sandbox.overlap import check_final_content
from tunecheck.sandbox.suites import SUITES_DIR

_DEVELOPMENT = frozenset({"dev", "calibration"})
# A suite file named for a split (<workflow>.final.draft.json) may hold only that split.
_SPLIT_NAMES = ("dev", "calibration", "final")


def _read_suite(
    path: Path,
) -> Suite:
    """Read one saved suite file; an invalid file is refused with its path."""
    try:
        return parse_suite_file(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path} is not a valid suite: {exc}") from exc


def _check_name_matches_split(
    path: Path,
    suite: Suite,
) -> None:
    """Refuse a suite file named for a split (dev, calibration, final) with other splits inside.

    Names come from the part between the workflow and the extension, so
    `customer_support_v1.final.draft.json` is a final suite.
    """
    named = [part for part in path.name.split(".")[1:-1] if part in _SPLIT_NAMES]
    splits = {case.split for case in suite.cases}
    for name in named:
        if splits != {name}:
            raise ValueError(
                f"{path} is named '{name}' but holds {sorted(splits)} cases; "
                "a suite's name and its split must agree"
            )


def check_final_families(
    suites: Iterable[Suite],
) -> None:
    """Refuse a final scenario family that a dev or calibration case in any suite uses.

    Args:
        suites: Every suite to compare, of any workflows and splits.

    Raises:
        ValueError: If a suite changed since it was built, a final family of
            a workflow is also in a dev or calibration case of that workflow, or a
            final case repeats a dev or calibration case's content (see overlap.py).
            The message names each family or case and the suites on both sides.
    """
    suites = list(suites)
    final: dict[tuple[str, str], set[str]] = {}
    development: dict[tuple[str, str], set[str]] = {}
    for suite in suites:
        suite.verify()
        for case in suite.cases:
            key = (suite.workflow, case.scenario_family)
            if case.split == "final":
                final.setdefault(key, set()).add(suite.ref)
            elif case.split in _DEVELOPMENT:
                development.setdefault(key, set()).add(suite.ref)
    clashes = sorted(final.keys() & development.keys())
    if clashes:
        lines = [
            f"{workflow} family {family!r}: final in {sorted(final[(workflow, family)])}, "
            f"dev or calibration in {sorted(development[(workflow, family)])}"
            for workflow, family in clashes
        ]
        raise ValueError(
            "final scenario families must not be used in dev or calibration:\n" + "\n".join(lines)
        )
    check_final_content(suites)


def check_suites_dir(
    suites_dir: Path = SUITES_DIR,
) -> list[Suite]:
    """Load every suite saved under suites_dir, subfolders included, and check their families.

    Frozen suites may get a folder of their own, so every JSON file below
    suites_dir is read, not only those at its top. A frozen file is read through its
    wrapper. Files directly in `suites_dir/reviews/` are review records and the
    eval builder's saved drafts, not suites, and are skipped; a folder named
    `reviews` anywhere else is read like any other.

    Args:
        suites_dir: The folder holding saved suites, one JSON file each.

    Returns:
        The suites, loaded and checked.

    Raises:
        ValueError: If a file is not a valid suite, or the suites share a family
            across final and dev or calibration (see check_final_families).
    """
    suites = []
    for path in sorted(suites_dir.rglob("*.json")):
        parts = path.relative_to(suites_dir).parts
        if len(parts) > 1 and parts[0] == "reviews":
            continue  # Review records are not suites.
        suite = _read_suite(path)
        _check_name_matches_split(path, suite)
        suites.append(suite)
    check_final_families(suites)
    return suites


def workflow_suites(
    workflow: str,
    suites_dir: Path = SUITES_DIR,
    workflows_dir: Path = WORKFLOWS_DIR,
) -> list[Suite]:
    """Load every saved suite of one workflow: default and named drafts, and frozen ones.

    Training's data check refuses training data that overlaps any evaluation
    case, so it needs the final and verification suites too, not only the
    default draft. Files are read as check_suites_dir reads them (every JSON
    file below suites_dir, frozen files unwrapped); `suites/reviews/` is skipped.

    A workflow with no config is refused, so a mistyped name cannot return no
    suites and let the data check pass every record. A real workflow with no
    saved suite yet returns an empty list.

    Args:
        workflow: Workflow id, e.g. customer_support_v1.
        suites_dir: The folder holding saved suites.
        workflows_dir: The folder holding workflow configs (<workflow>.yaml).

    Returns:
        The workflow's suites, each verified, sorted by ref. Suites of other
        workflows are left out.

    Raises:
        ValueError: If workflows_dir has no <workflow>.yaml, a file is not a
            valid suite (the message gives its path), or a suite changed since
            it was built.
    """
    if not (workflows_dir / f"{workflow}.yaml").is_file():
        raise ValueError(
            f"unknown workflow {workflow!r}: no {workflow}.yaml in {workflows_dir}; "
            "check the workflow name"
        )
    suites = []
    for path in sorted(suites_dir.rglob("*.json")):
        parts = path.relative_to(suites_dir).parts
        if len(parts) > 1 and parts[0] == "reviews":
            continue  # Review records are not suites, as in check_suites_dir.
        suite = _read_suite(path)
        if suite.workflow == workflow:
            suite.verify()
            suites.append(suite)
    return sorted(suites, key=lambda suite: suite.ref)
