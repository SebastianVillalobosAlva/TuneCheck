"""One-factor variants: each moves only the scores its factor should, and a wrong one is caught."""

import json
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, Suite, WorkflowConfig
from tunecheck.sandbox import build_suite
from tunecheck.sandbox.loader import load_seed_state, load_workflow
from tunecheck.sandbox.suites import (
    SUITES_DIR,
    GenericDraftFile,
    load_drafts,
    ticket_drafts_to_generic,
)
from tunecheck.sandbox.variants import (
    BASE_CASES,
    EXPECTED_DELTAS,
    FACTORS,
    SUITE_NAME,
    build_variants,
    check_variant,
    load_variant_drafts,
    make_variants,
)

WORKFLOW = "customer_support_v2"
RESULTS = Path(__file__).resolve().parents[2] / "evals" / "results" / "difficulty"


@pytest.fixture(scope="module")
def cfg() -> WorkflowConfig:
    return load_workflow(WORKFLOW)


@pytest.fixture(scope="module")
def seed_state(cfg: WorkflowConfig) -> dict[str, Any]:
    return load_seed_state(cfg)


@pytest.fixture(scope="module")
def base_file() -> GenericDraftFile:
    return ticket_drafts_to_generic(load_drafts(WORKFLOW, SUITES_DIR))


@pytest.fixture(scope="module")
def built(
    cfg: WorkflowConfig,
    seed_state: dict[str, Any],
    base_file: GenericDraftFile,
) -> tuple[Suite, dict[str, Case]]:
    suite = build_suite(cfg, seed_state, base_file)
    return suite, {c.case_id: c for c in suite.cases}


@pytest.fixture(scope="module")
def made(
    cfg: WorkflowConfig,
    seed_state: dict[str, Any],
    base_file: GenericDraftFile,
) -> tuple[GenericDraftFile, list[Any]]:
    return build_variants(cfg, seed_state, base_file)


def _variant_case(
    cfg: WorkflowConfig,
    seed_state: dict[str, Any],
    base_file: GenericDraftFile,
    base_id: str,
    factor: str,
) -> Case:
    base = next(d for d in base_file.cases if d.id == base_id)
    draft = dict(make_variants(base))[factor]
    return build_suite(cfg, seed_state, base_file.model_copy(update={"cases": [draft]})).cases[0]


def test_every_kept_variant_moved_only_its_factor(made: tuple[GenericDraftFile, list[Any]]) -> None:
    drafts, records = made
    kept = {c.id for c in drafts.cases}
    for record in records:
        assert (record.variant_id in kept) == (not record.problems), record
    assert {r.factor for r in records if not r.problems} == set(FACTORS)


def test_left_out_variants_say_why(made: tuple[GenericDraftFile, list[Any]]) -> None:
    _, records = made
    left_out = [r for r in records if r.problems]
    assert left_out, (
        "the escalation cases cannot take a lookup or rule variant, so some are left out"
    )
    assert all(r.problems for r in left_out)


def test_variants_keep_the_base_scenario_family(
    made: tuple[GenericDraftFile, list[Any]],
    base_file: GenericDraftFile,
) -> None:
    drafts, _ = made
    families = {d.id: d.family for d in base_file.cases}
    for draft in drafts.cases:
        base_id = "-".join(draft.id.split("-")[:2])
        assert draft.family == families[base_id]
    assert len({d.id for d in drafts.cases}) == len(drafts.cases)


def test_expected_outcomes_come_from_code(
    cfg: WorkflowConfig,
    seed_state: dict[str, Any],
    base_file: GenericDraftFile,
    built: tuple[Suite, dict[str, Case]],
) -> None:
    _, bases = built
    base = bases["cs-001"]
    reading = _variant_case(cfg, seed_state, base_file, "cs-001", "reading")
    assert reading.expected.required_state == base.expected.required_state
    more = _variant_case(cfg, seed_state, base_file, "cs-001", "more_changes")
    assert len(more.expected.required_state) == len(base.expected.required_state) + 1
    forbidden = _variant_case(cfg, seed_state, base_file, "cs-001", "more_rules")
    # The forbidden change must stay undone: the payment method is expected at its seed value.
    pay = forbidden.expected.required_state["customers.C1.payment_method"]
    assert pay == seed_state["customers"]["C1"]["payment_method"]
    assert pay != "Visa ending 9999"


def test_variant_that_changes_the_wrong_thing_is_caught(
    cfg: WorkflowConfig,
    seed_state: dict[str, Any],
    base_file: GenericDraftFile,
    built: tuple[Suite, dict[str, Case]],
) -> None:
    _, bases = built
    base = bases["cs-001"]
    more_rules = _variant_case(cfg, seed_state, base_file, "cs-001", "more_rules")
    ok = check_variant(cfg, seed_state, "more_rules", base, more_rules)
    assert ok.problems == []
    wrong = check_variant(cfg, seed_state, "more_changes", base, more_rules)
    assert wrong.problems, "a forbidden request is not one more change"
    same = check_variant(cfg, seed_state, "reading", base, base)
    assert any("reading grade rose" in p for p in same.problems)
    easier = check_variant(cfg, seed_state, "lookup3", base, base)
    assert any("lookups_needed" in p for p in easier.problems)


def test_unknown_factor_and_unknown_base_are_errors(
    cfg: WorkflowConfig,
    seed_state: dict[str, Any],
    base_file: GenericDraftFile,
    built: tuple[Suite, dict[str, Case]],
) -> None:
    _, bases = built
    with pytest.raises(ValueError, match="unknown factor"):
        check_variant(cfg, seed_state, "harder", bases["cs-001"], bases["cs-001"])
    with pytest.raises(ValueError, match="not in the drafts file"):
        build_variants(cfg, seed_state, base_file, ("cs-999",))


def test_every_base_case_exists_and_every_factor_has_deltas(base_file: GenericDraftFile) -> None:
    ids = {d.id for d in base_file.cases}
    assert set(BASE_CASES) <= ids
    assert set(EXPECTED_DELTAS) == set(FACTORS)


def test_saved_files_match_a_fresh_run(
    cfg: WorkflowConfig,
    seed_state: dict[str, Any],
    made: tuple[GenericDraftFile, list[Any]],
) -> None:
    """The committed drafts, built suite, and check record agree with the code."""
    drafts, records = made
    saved = load_variant_drafts(WORKFLOW, RESULTS)
    assert [d.id for d in saved.cases] == [d.id for d in drafts.cases]
    suite = build_suite(cfg, seed_state, saved)
    on_disk = Suite.model_validate_json(
        (SUITES_DIR / f"{WORKFLOW}.{SUITE_NAME}.draft.json").read_text(encoding="utf-8")
    )
    assert on_disk == suite
    assert not on_disk.frozen
    report = json.loads((RESULTS / f"{WORKFLOW}.{SUITE_NAME}.check.json").read_text("utf-8"))
    assert report["suite"] == suite.ref
    assert len(report["records"]) == len(records)
