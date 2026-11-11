"""Final scenario families stay out of dev and calibration across separate suites."""

from pathlib import Path

import pytest

from tunecheck.contracts import Case, Suite, content_hash
from tunecheck.sandbox import check_final_families, check_suites_dir, load_draft_suite

WORKFLOW = "customer_support_v1"


def _suite(split: str, families: list[str], workflow: str = WORKFLOW, prefix: str = "x") -> Suite:
    """A suite of workflow 1 draft cases, relabeled to the given split and families."""
    template = load_draft_suite(WORKFLOW).cases[0]
    cases = [
        Case.model_validate(
            template.model_dump()
            | {
                "case_id": f"{prefix}-{i}",
                "workflow": workflow,
                "scenario_family": family,
                "split": split,
            }
        )
        for i, family in enumerate(families)
    ]
    return Suite(workflow=workflow, revision=content_hash(cases), cases=cases)


def test_the_committed_suites_keep_final_families_apart() -> None:
    """The guard on suites/: a final suite that reuses a dev family fails here, in CI."""
    assert check_suites_dir()


@pytest.mark.parametrize("development", ["dev", "calibration"])
def test_a_final_family_in_another_suites_development_split_is_refused(development: str) -> None:
    dev = _suite(development, ["address_change", "billing_change"], prefix="d")
    final = _suite("final", ["billing_change", "new_family"], prefix="f")
    with pytest.raises(ValueError, match="'billing_change'") as caught:
        check_final_families([dev, final])
    assert dev.ref in str(caught.value) and final.ref in str(caught.value)
    assert "address_change" not in str(caught.value)


def test_suites_that_keep_their_families_apart_pass() -> None:
    dev = _suite("dev", ["address_change"], prefix="d")
    calibration = _suite("calibration", ["address_change"], prefix="c")  # May share with dev.
    final = _suite("final", ["new_family"], prefix="f")
    final_again = _suite("final", ["new_family"], prefix="g")  # Finals may share.
    check_final_families([dev, calibration, final, final_again])


def test_the_same_family_name_in_another_workflow_is_not_a_clash() -> None:
    dev = _suite("dev", ["address_change"], prefix="d")
    other = _suite("final", ["address_change"], workflow="other_workflow_v1", prefix="o")
    check_final_families([dev, other])


def test_a_suite_edited_after_it_was_built_is_refused() -> None:
    suite = _suite("dev", ["address_change"])
    suite.cases[0].expected.required_state["customers.C1.shipping_address"] = "elsewhere"
    with pytest.raises(ValueError, match="changed after it was built"):
        check_final_families([suite])


def test_a_folder_is_checked_file_by_file(tmp_path: Path) -> None:
    assert check_suites_dir(tmp_path) == []
    (tmp_path / "a.json").write_text(
        _suite("dev", ["billing_change"], prefix="d").model_dump_json()
    )
    (tmp_path / "b.json").write_text(
        _suite("final", ["billing_change"], prefix="f").model_dump_json()
    )
    with pytest.raises(ValueError, match="'billing_change'"):
        check_suites_dir(tmp_path)
    (tmp_path / "b.json").write_text("{not a suite")
    with pytest.raises(ValueError, match=r"b\.json is not a valid suite"):
        check_suites_dir(tmp_path)


def test_a_suite_in_a_subfolder_is_checked_too(tmp_path: Path) -> None:
    """Frozen suites may live in suites/frozen/; a clash there must not pass unseen."""
    (tmp_path / "a.json").write_text(
        _suite("dev", ["billing_change"], prefix="d").model_dump_json()
    )
    (tmp_path / "frozen").mkdir()
    final = _suite("final", ["billing_change"], prefix="f")
    (tmp_path / "frozen" / "b.json").write_text(final.model_dump_json())
    with pytest.raises(ValueError, match="'billing_change'"):
        check_suites_dir(tmp_path)
    (tmp_path / "frozen" / "b.json").write_text(
        _suite("final", ["new"], prefix="f").model_dump_json()
    )
    assert len(check_suites_dir(tmp_path)) == 2
