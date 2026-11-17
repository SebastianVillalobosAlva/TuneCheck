"""HeldoutTemplates: a mapping that matches its task_heldout suite builds, and others fail."""

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import Case, HeldoutTemplates, Suite, content_hash


def _suite(
    case_data: dict[str, Any],
    families: dict[str, str],
    split: str = "task_heldout",
) -> Suite:
    """A customer_support_v1 suite with one case per id, in the given families."""
    cases = [
        {**copy.deepcopy(case_data), "case_id": case_id, "scenario_family": family, "split": split}
        for case_id, family in families.items()
    ]
    revision = content_hash([Case.model_validate(case) for case in cases])
    return Suite.model_validate(
        {"workflow": "customer_support_v1", "revision": revision, "cases": cases}
    )


FAMILIES = {
    "ho-1": "address_change",
    "ho-2": "address_change",
    "ho-3": "email_change",
    "ho-4": "email_change",
}
TEMPLATES = {"ho-1": "t01", "ho-2": "t02", "ho-3": "t03", "ho-4": "t04"}


def _mapping(suite: Suite, templates: dict[str, str] | None = None) -> HeldoutTemplates:
    return HeldoutTemplates(suite_ref=suite.ref, templates=templates or dict(TEMPLATES))


def test_a_mapping_that_covers_its_suite_passes(case_data: dict[str, Any]) -> None:
    suite = _suite(case_data, FAMILIES)
    mapping = _mapping(suite)
    mapping.check_suite(suite)
    assert len(mapping.heldout_set_hash) == 12
    assert HeldoutTemplates.model_validate_json(mapping.model_dump_json()) == mapping


def test_an_empty_mapping_is_rejected() -> None:
    with pytest.raises(ValidationError):
        HeldoutTemplates(suite_ref="customer_support_v1@abc", templates={})


def test_the_hash_changes_with_a_template_or_the_suite(case_data: dict[str, Any]) -> None:
    suite = _suite(case_data, FAMILIES)
    base = _mapping(suite).heldout_set_hash
    assert _mapping(suite, {**TEMPLATES, "ho-4": "t05"}).heldout_set_hash != base
    other = _suite(case_data, {**FAMILIES, "ho-5": "email_change"})
    assert HeldoutTemplates(suite_ref=other.ref, templates=TEMPLATES).heldout_set_hash != base
    # Key order does not matter: the same mapping gives the same hash.
    reordered = dict(reversed(list(TEMPLATES.items())))
    assert _mapping(suite, reordered).heldout_set_hash == base


def test_a_mapping_for_another_suite_is_rejected(case_data: dict[str, Any]) -> None:
    suite = _suite(case_data, FAMILIES)
    other = _suite(case_data, {**FAMILIES, "ho-5": "email_change"})
    with pytest.raises(ValueError, match="the mapping is for suite"):
        _mapping(suite).check_suite(other)


def test_a_suite_of_another_split_is_rejected(case_data: dict[str, Any]) -> None:
    dev = _suite(case_data, FAMILIES, split="dev")
    with pytest.raises(ValueError, match="not a task_heldout suite"):
        _mapping(dev).check_suite(dev)


def test_a_missing_or_extra_ticket_is_rejected(case_data: dict[str, Any]) -> None:
    suite = _suite(case_data, FAMILIES)
    missing = {k: v for k, v in TEMPLATES.items() if k != "ho-4"}
    with pytest.raises(ValueError, match=r"missing \['ho-4'\]"):
        _mapping(suite, missing).check_suite(suite)
    with pytest.raises(ValueError, match=r"not in the suite \['ho-9'\]"):
        _mapping(suite, {**TEMPLATES, "ho-9": "t04"}).check_suite(suite)


def test_a_template_across_two_families_is_rejected(case_data: dict[str, Any]) -> None:
    suite = _suite(case_data, FAMILIES)
    with pytest.raises(ValueError, match="more than one scenario family"):
        _mapping(suite, {**TEMPLATES, "ho-3": "t01"}).check_suite(suite)


def test_a_family_with_one_template_is_rejected(case_data: dict[str, Any]) -> None:
    suite = _suite(case_data, FAMILIES)
    one_template = {**TEMPLATES, "ho-2": "t01"}
    with pytest.raises(ValueError, match=r"at least 2 templates: \{'address_change': \['t01'\]"):
        _mapping(suite, one_template).check_suite(suite)


def test_a_family_with_two_templates_passes(case_data: dict[str, Any]) -> None:
    # Three tickets on two templates in one family is enough.
    wide = _suite(case_data, {**FAMILIES, "ho-5": "address_change"})
    _mapping(wide, {**TEMPLATES, "ho-5": "t01"}).check_suite(wide)


def test_a_suite_edited_after_it_was_built_is_rejected(case_data: dict[str, Any]) -> None:
    suite = _suite(case_data, FAMILIES)
    mapping = _mapping(suite)
    suite.cases[0].expected.required_state["customers.C1.shipping_address"] = "elsewhere"
    with pytest.raises(ValueError, match="changed after it was built"):
        mapping.check_suite(suite)
