"""Build, save, and load a task_heldout suite with its ticket-template mapping.

Held-out task accuracy (docs/decisions/0003-task-and-regression-metrics.md) needs
about 100 held-out tickets per training source, from at least 2 ticket templates
per scenario family, and a mapping from each ticket to its template. Audit's
generator writes the tickets; its templates stay out of the repo until labels
lock. Sandbox does not write tickets. This module turns Audit's ticket drafts
into a checked suite and mapping, with expected outcomes computed by code
(hard rule 3), the same way as every other suite.

Where the template id lives: on each draft, as `template`, next to the case it
describes. A separate case-id-to-template dict could drift from the cases (a
renamed id, a forgotten ticket). `HeldoutCaseDraft` extends the generic draft
with that one field, so dev, calibration and final drafts still refuse a
`template` key. The suite itself carries no template (a new Case field would
change every suite's revision); the mapping is built from the drafts and its
`heldout_set_hash` covers both.

Held-out sets are sealed. A source's held-out results reveal a candidate's kind,
so the suite and mapping must stay out of `suites/`, which `check_suites_dir`
and `workflow_suites` read and which is committed. The default save location is
`heldout/` at the repo root, outside `suites/`. Keep real held-out sets in
Audit's sealed folder until final labels lock.
"""

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import Field

from tunecheck.contracts import (
    HeldoutTemplates,
    Suite,
    WorkflowConfig,
)
from tunecheck.sandbox.expected import compute_expected
from tunecheck.sandbox.loader import WORKFLOWS_DIR, load_yaml
from tunecheck.sandbox.suites import (
    GENERIC_FORMAT,
    GenericCaseDraft,
    GenericDraftFile,
    Text,
    build_suite,
)

logger = logging.getLogger(__name__)

HELDOUT_DIR = WORKFLOWS_DIR.parent / "heldout"
SUITE_FILE = "suite.json"
TEMPLATES_FILE = "templates.json"
_SPLIT = "task_heldout"


class HeldoutCaseDraft(GenericCaseDraft):
    """A generic case draft that also names the ticket template it came from."""

    template: Text | None = Field(
        default=None, description="The ticket template id, neutral such as 't07'. Required."
    )


class HeldoutDraftFile(GenericDraftFile):
    """A generic drafts file of held-out tickets; every case names its template.

    The split must be task_heldout; build_heldout_suite refuses any other.
    """

    cases: list[HeldoutCaseDraft] = Field(min_length=1)  # type: ignore[assignment]


def parse_heldout_drafts(
    data: Any,
) -> HeldoutDraftFile:
    """Validate parsed held-out drafts data (`format: generic`, a `template` on each case).

    Raises:
        ValueError: If the data is not a mapping or is invalid.
    """
    if not isinstance(data, dict):
        raise ValueError("a drafts file must be a mapping with a workflow and cases")
    return HeldoutDraftFile.model_validate(data)


def load_heldout_drafts(
    path: Path,
) -> HeldoutDraftFile:
    """Load and validate a held-out drafts YAML file from any path."""
    return parse_heldout_drafts(load_yaml(path.read_text(encoding="utf-8")))


def _check_drafts(
    drafts: HeldoutDraftFile,
) -> None:
    """Refuse drafts that are not held-out, reuse an id, or lack a template."""
    if drafts.split != _SPLIT:
        raise ValueError(f"held-out drafts must have split '{_SPLIT}', not '{drafts.split}'")
    ids = [draft.id for draft in drafts.cases]
    reused = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if reused:
        raise ValueError(f"case ids used more than once: {reused}")
    missing = [draft.id for draft in drafts.cases if draft.template is None]
    if missing:
        raise ValueError(f"every held-out case needs a template; none for {missing}")


def _generic_file(
    drafts: HeldoutDraftFile,
) -> GenericDraftFile:
    """The same cases as plain generic drafts, with the templates dropped."""
    cases = [
        GenericCaseDraft.model_validate(draft.model_dump(exclude={"template"}))
        for draft in drafts.cases
    ]
    return GenericDraftFile(
        format=GENERIC_FORMAT,
        workflow=drafts.workflow,
        split=_SPLIT,
        role=drafts.role,
        cases=cases,
    )


def build_heldout_suite(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    drafts: HeldoutDraftFile,
    *,
    name: str,
) -> tuple[Suite, HeldoutTemplates]:
    """Build a task_heldout suite and its template mapping from ticket drafts.

    The suite comes from the same builder as every other suite (`build_suite`),
    so expected outcomes are computed by code. The mapping is then checked
    against the suite with `HeldoutTemplates.check_suite`.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        drafts: Held-out drafts, each case with its `template`.
        name: A label for log messages only, such as the training source.

    Returns:
        The suite and the mapping from case id to template.

    Raises:
        ValueError: If the split is not task_heldout, a case id is used twice, a
            case has no template, a draft is broken (the message names the case),
            a template spans two scenario families, or a family has fewer than
            MIN_TEMPLATES_PER_FAMILY templates (the message names them).
    """
    _check_drafts(drafts)
    suite = build_suite(config, seed_state, _generic_file(drafts))
    templates = HeldoutTemplates(
        suite_ref=suite.ref,
        templates={draft.id: str(draft.template) for draft in drafts.cases},
    )
    templates.check_suite(suite)
    logger.info(
        f"built held-out suite {name}: {len(suite.cases)} cases, "
        f"{len(set(templates.templates.values()))} templates, hash {templates.heldout_set_hash}"
    )
    return suite, templates


def save_heldout(
    suite: Suite,
    templates: HeldoutTemplates,
    out_dir: Path | None = None,
) -> Path:
    """Write the suite and mapping side by side as suite.json and templates.json.

    The default folder is heldout/<workflow>@<revision>/ at the repo root, outside
    suites/. Held-out sets are sealed: do not put them under suites/, and do not
    commit real ones before final labels lock.

    Args:
        suite: The built suite.
        templates: Its mapping.
        out_dir: Where to write; must not exist yet.

    Returns:
        The folder written.

    Raises:
        ValueError: If the mapping does not fit the suite.
        FileExistsError: If out_dir already exists. Nothing is overwritten.
    """
    templates.check_suite(suite)
    folder = out_dir if out_dir is not None else HELDOUT_DIR / f"{suite.workflow}@{suite.revision}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / SUITE_FILE).write_text(suite.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (folder / TEMPLATES_FILE).write_text(
        json.dumps(templates.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return folder


def _check_expected(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    suite: Suite,
) -> None:
    """Refuse a suite whose stored expected outcome differs from what code computes today."""
    for case in suite.cases:
        expected = compute_expected(
            config,
            seed_state,
            case.role,
            case.state_patch,
            case.facts,
            case.requested_actions,
            case.expected.escalation_arguments,
        )
        if expected != case.expected:
            raise ValueError(
                f"{case.case_id}: the saved expected outcome is not what code computes"
            )


def load_heldout(
    out_dir: Path,
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    drafts: HeldoutDraftFile | None = None,
) -> tuple[Suite, HeldoutTemplates]:
    """Load a saved held-out suite and mapping, and check them again.

    Args:
        out_dir: A folder written by save_heldout.
        config: The workflow.
        seed_state: The workflow's seed state.
        drafts: If given, the suite and mapping must equal what these drafts build now.

    Returns:
        The suite and mapping.

    Raises:
        ValueError: If a file is invalid, the suite or a case changed since it was
            built, the mapping does not fit the suite, an expected outcome differs
            from the code's, or the set differs from the one the drafts build.
    """
    suite = Suite.model_validate_json((out_dir / SUITE_FILE).read_text(encoding="utf-8"))
    templates = HeldoutTemplates.model_validate_json(
        (out_dir / TEMPLATES_FILE).read_text(encoding="utf-8")
    )
    if suite.workflow != config.workflow:
        raise ValueError(f"the suite is for '{suite.workflow}', not '{config.workflow}'")
    templates.check_suite(suite)
    _check_expected(config, seed_state, suite)
    if drafts is not None:
        rebuilt, rebuilt_templates = build_heldout_suite(config, seed_state, drafts, name="reload")
        if rebuilt != suite or rebuilt_templates != templates:
            raise ValueError("the saved held-out set differs from the one the drafts build")
    return suite, templates
