"""Final scenario families stay out of dev and calibration across separate suites."""

from pathlib import Path

import pytest

from tunecheck.contracts import Case, Suite, content_hash
from tunecheck.sandbox import (
    check_final_families,
    check_suites_dir,
    load_draft_suite,
    workflow_suites,
)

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
                # Each case is its own situation, so only families can clash in these tests.
                "request": f"Please handle ticket {prefix}-{i}.",
                "state_patch": {f"tickets.{prefix}{i}": {"customer_id": "C1", "subject": prefix}},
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


# ---- workflow_suites ----


def _save(
    path: Path,
    suite: Suite,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(suite.model_dump_json(), encoding="utf-8")


def test_workflow_suites_returns_every_saved_suite_of_the_workflow(tmp_path: Path) -> None:
    default = _suite("dev", ["a"], prefix="d")
    named = _suite("final", ["b"], prefix="f")
    verification = _suite("calibration", ["c"], prefix="v")
    other = _suite("dev", ["a"], workflow="other_v1", prefix="o")
    _save(tmp_path / f"{WORKFLOW}.draft.json", default)
    _save(tmp_path / f"{WORKFLOW}.final.draft.json", named)
    _save(tmp_path / "frozen" / f"{WORKFLOW}.verification.json", verification)
    _save(tmp_path / "other_v1.draft.json", other)
    _save(tmp_path / "reviews" / f"{WORKFLOW}.review.json", _suite("dev", ["z"], prefix="r"))
    found = workflow_suites(WORKFLOW, tmp_path)
    assert [suite.ref for suite in found] == sorted([default.ref, named.ref, verification.ref])
    assert other.ref not in [suite.ref for suite in found]


def test_workflow_suites_refuses_a_workflow_with_no_config(tmp_path: Path) -> None:
    """A mistyped name must not return [] and let Training's data check pass every record."""
    _save(tmp_path / "nothing_v1.draft.json", _suite("dev", ["a"], workflow="nothing_v1"))
    with pytest.raises(ValueError, match="unknown workflow 'nothing_v1'"):
        workflow_suites("nothing_v1", tmp_path)
    with pytest.raises(ValueError, match="unknown workflow"):
        workflow_suites("customer_suport_v1")


def test_workflow_suites_returns_empty_for_a_real_workflow_with_no_suite(tmp_path: Path) -> None:
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    (workflows / "new_v1.yaml").write_text("name: new_v1\n", encoding="utf-8")
    suites = tmp_path / "suites"
    _save(suites / f"{WORKFLOW}.draft.json", _suite("dev", ["a"]))
    assert workflow_suites("new_v1", suites, workflows) == []


def test_workflow_suites_refuses_a_bad_file_with_its_path(tmp_path: Path) -> None:
    _save(tmp_path / f"{WORKFLOW}.draft.json", _suite("dev", ["a"]))
    (tmp_path / "frozen").mkdir()
    (tmp_path / "frozen" / "broken.json").write_text("{not a suite", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.json is not a valid suite"):
        workflow_suites(WORKFLOW, tmp_path)


def test_workflow_suites_refuses_a_suite_changed_after_it_was_built(tmp_path: Path) -> None:
    suite = _suite("dev", ["a", "b"])
    text = suite.model_dump_json().replace('"a"', '"changed"', 1)
    (tmp_path / f"{WORKFLOW}.draft.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        workflow_suites(WORKFLOW, tmp_path)


def test_workflow_suites_reads_the_committed_folder() -> None:
    """Named suites may be committed beside the default one, so more than one is fine."""
    suites = workflow_suites(WORKFLOW)
    assert suites and {suite.workflow for suite in suites} == {WORKFLOW}
    assert load_draft_suite(WORKFLOW).ref in [suite.ref for suite in suites]


# ---- a final case may not be a dev case under a new name ----


def _copy_as_final(
    dev: Suite,
    workflow: str | None = None,
    **changes: object,
) -> Suite:
    """The dev suite's cases as a final suite: new ids and families, content as given."""
    workflow = workflow or dev.workflow
    cases = [
        Case.model_validate(
            case.model_dump()
            | {
                "case_id": f"f-{i}",
                "scenario_family": f"new_{i}",
                "split": "final",
                "workflow": workflow,
            }
            | changes
        )
        for i, case in enumerate(dev.cases)
    ]
    return Suite(workflow=workflow, revision=content_hash(cases), cases=cases)


def test_dev_cases_renamed_into_a_final_suite_are_refused() -> None:
    dev = _suite("dev", ["address_change", "billing_change"], prefix="d")
    final = _copy_as_final(dev)
    assert not {c.scenario_family for c in final.cases} & {c.scenario_family for c in dev.cases}
    with pytest.raises(ValueError, match="final case f-0 .* repeats d-0") as caught:
        check_final_families([dev, final])
    assert dev.ref in str(caught.value) and final.ref in str(caught.value)


def test_the_same_records_and_requested_changes_are_the_same_case_even_reworded() -> None:
    dev = _suite("calibration", ["address_change"], prefix="d")
    reworded = _copy_as_final(dev, request="Could you look at the new ticket, please?")
    with pytest.raises(ValueError, match="repeats d-0"):
        check_final_families([dev, reworded])


def test_the_same_request_and_records_with_other_asks_are_the_same_case() -> None:
    dev = _suite("dev", ["address_change"], prefix="d")
    other_asks = _copy_as_final(dev, requested_actions=[])
    with pytest.raises(ValueError, match="repeats d-0"):
        check_final_families([dev, other_asks])


def test_final_cases_with_their_own_records_pass_the_content_check() -> None:
    dev = _suite("dev", ["address_change"], prefix="d")
    check_final_families([dev, _suite("final", ["new_family"], prefix="f")])
    # The same content in another workflow is not a clash.
    check_final_families([dev, _copy_as_final(dev, workflow="other_workflow_v1")])


def test_a_dev_copy_is_refused_when_loaded_from_a_folder(tmp_path: Path) -> None:
    dev = _suite("dev", ["address_change"], prefix="d")
    _save(tmp_path / f"{WORKFLOW}.draft.json", dev)
    _save(tmp_path / f"{WORKFLOW}.final.draft.json", _copy_as_final(dev))
    with pytest.raises(ValueError, match="repeats d-0"):
        check_suites_dir(tmp_path)


# ---- a suite file's name must agree with its split ----


@pytest.mark.parametrize(
    ("file_name", "split", "ok"),
    [
        (f"{WORKFLOW}.final.draft.json", "dev", False),
        (f"{WORKFLOW}.calibration.draft.json", "final", False),
        (f"{WORKFLOW}.dev.draft.json", "calibration", False),
        (f"{WORKFLOW}.final.draft.json", "final", True),
        (f"{WORKFLOW}.calibration.draft.json", "calibration", True),
        (f"{WORKFLOW}.extra.draft.json", "dev", True),  # Other names say nothing about the split.
        (f"{WORKFLOW}.draft.json", "dev", True),
    ],
)
def test_a_suite_file_named_for_a_split_must_hold_that_split(
    tmp_path: Path,
    file_name: str,
    split: str,
    ok: bool,
) -> None:
    _save(tmp_path / file_name, _suite(split, ["a"]))
    if ok:
        assert len(check_suites_dir(tmp_path)) == 1
        return
    with pytest.raises(ValueError, match="name and its split must agree"):
        check_suites_dir(tmp_path)
