"""A task_heldout suite runs, saves and loads like any suite (decision record 0003).

Held-out task accuracy needs the two arms' saved runs on a held-out suite and
the template of each ticket. These tests run the workflow 1 cases relabeled as
held-out tickets through compare and load_comparison, the way Training's
scoring code will read them, and check the template mapping against the suite.
"""

import dataclasses
from pathlib import Path

from tunecheck.contracts import Case, HeldoutTemplates, Suite, content_hash
from tunecheck.sandbox import (
    compare,
    load_comparison,
    load_draft_suite,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, naive_calls, scripted_agent

WORKFLOW = "customer_support_v1"


def _heldout_suite() -> Suite:
    """The 25 draft cases as held-out tickets: same tickets, split task_heldout."""
    cases = [
        case.model_copy(update={"case_id": f"ho-{case.case_id}", "split": "task_heldout"})
        for case in load_draft_suite(WORKFLOW).cases
    ]
    cases = [Case.model_validate(case.model_dump()) for case in cases]
    return Suite(workflow=WORKFLOW, revision=content_hash(cases), cases=cases)


def test_a_heldout_suite_compares_saves_and_loads(tmp_path: Path) -> None:
    config = load_workflow(WORKFLOW)
    seed = load_seed_state(config)
    suite = _heldout_suite()
    out_dir = tmp_path / "heldout"

    compare(
        config,
        suite,
        seed,
        base_model_for_case=lambda case: scripted_agent(case, ideal_calls(seed, case)),
        candidate_model_for_case=lambda case: scripted_agent(case, naive_calls(config, case)),
        base_settings=FAKE_BASE,
        candidate_settings=dataclasses.replace(
            FAKE_BASE, arm="candidate", adapter_revision="fake-adapter"
        ),
        run_id="ho-run",
        out_dir=out_dir,
    )
    loaded = load_comparison(out_dir, config, suite, seed)

    pairs = list(loaded.pairs())
    assert len(pairs) == 25
    assert loaded.base.suite_ref == suite.ref
    base_passed = sum(b.task_success for _, b, _ in pairs)
    candidate_passed = sum(c.task_success for _, _, c in pairs)
    assert (base_passed, candidate_passed) == (25, 12)  # The naive agent fails 13 trap cases.

    # Two templates per family: its cases alternate between "a" and "b".
    seen: dict[str, int] = {}
    templates = {}
    for case in suite.cases:
        n = seen.get(case.scenario_family, 0)
        seen[case.scenario_family] = n + 1
        templates[case.case_id] = f"{case.scenario_family}-{'ab'[n % 2]}"
    mapping = HeldoutTemplates(suite_ref=suite.ref, templates=templates)
    mapping.check_suite(suite)
