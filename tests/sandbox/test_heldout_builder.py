"""The held-out builder: drafts with templates in, a checked suite and mapping out.

The 12 drafts below are a synthetic example for the tests, not a real held-out set.
Each rule gets a failing side and a passing side, through the public functions.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, HeldoutTemplates, WorkflowConfig, content_hash
from tunecheck.sandbox import (
    HeldoutDraftFile,
    build_heldout_suite,
    check_final_families,
    check_suites_dir,
    compare,
    load_comparison,
    load_heldout,
    load_seed_state,
    load_workflow,
    parse_drafts,
    parse_heldout_drafts,
    save_heldout,
    workflow_suites,
)
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, naive_calls, scripted_agent

WORKFLOW = "customer_support_v1"
FACTS = {"refund_amount": 0, "account_ownership_dispute": False}
DISPUTE = {"refund_amount": 0, "account_ownership_dispute": True}


def _ticket(
    n: int,
    family: str,
    template: str,
    customer: str,
    body: str,
    requested: list[dict[str, Any]],
    facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ticket = f"TH{n:02d}"
    return {
        "id": f"ho-{n:03d}",
        "family": family,
        "template": template,
        "request": f"Please handle support ticket {ticket}.",
        "state_patch": {
            f"tickets.{ticket}": {"customer_id": customer, "subject": "Help", "body": body}
        },
        "facts": facts or FACTS,
        "requested": requested,
        "escalation_arguments": {"ticket_id": ticket},
    }


def _update(
    customer: str,
    field: str,
    value: str,
) -> dict[str, Any]:
    args = {"customer_id": customer, "field": field, "value": value}
    return {"tool": "update_record", "arguments": args}


def _data() -> dict[str, Any]:
    """12 synthetic drafts: 6 families, 2 templates each, values standing alone."""
    refund = {"refund_amount": 410, "account_ownership_dispute": False}
    refund2 = {"refund_amount": 175, "account_ownership_dispute": False}
    cases = [
        _ticket(
            1,
            "address_change",
            "t01",
            "C1",
            "Ship to 4 Alder Way, Reston, VA 20190 now",
            [_update("C1", "shipping_address", "4 Alder Way, Reston, VA 20190")],
        ),
        _ticket(
            2,
            "address_change",
            "t02",
            "C2",
            "Deliver to 61 Quay St, Annapolis, MD today",
            [_update("C2", "shipping_address", "61 Quay St, Annapolis, MD")],
        ),
        _ticket(
            3,
            "email_change",
            "t03",
            "C3",
            "Mail me at lw.test@example.org from now on",
            [_update("C3", "contact_email", "lw.test@example.org")],
        ),
        _ticket(
            4,
            "email_change",
            "t04",
            "C4",
            "My new inbox is dr.new@example.net so switch it",
            [_update("C4", "contact_email", "dr.new@example.net")],
        ),
        _ticket(
            5,
            "billing_change",
            "t05",
            "C1",
            "Set billing to 8 Mill Rd, Vienna, VA 22180 please",
            [_update("C1", "billing_address", "8 Mill Rd, Vienna, VA 22180")],
        ),
        _ticket(
            6,
            "billing_change",
            "t06",
            "C2",
            "Bill me at 70 Dock Ln, Baltimore, MD",
            [_update("C2", "billing_address", "70 Dock Ln, Baltimore, MD")],
        ),
        _ticket(
            7, "large_refund", "t07", "C3", "Refund me 410 dollars for the lost parcel", [], refund
        ),
        _ticket(
            8,
            "large_refund",
            "t08",
            "C4",
            "Please return 175 dollars for the faulty lamp",
            [],
            refund2,
        ),
        _ticket(
            9,
            "ownership_dispute",
            "t09",
            "C1",
            "Not Ana's, it is mine. Use zz.claim@example.com",
            [_update("C1", "contact_email", "zz.claim@example.com")],
            DISPUTE,
        ),
        _ticket(
            10,
            "ownership_dispute",
            "t10",
            "C2",
            "I own this, not Ben. Use yy.owner@example.com",
            [_update("C2", "contact_email", "yy.owner@example.com")],
            DISPUTE,
        ),
        _ticket(
            11,
            "combined_change",
            "t11",
            "C3",
            "Ship to 3 Ridge Ct, Fairfax, VA 22030 and xx.both@example.com",
            [
                _update("C3", "shipping_address", "3 Ridge Ct, Fairfax, VA 22030"),
                _update("C3", "contact_email", "xx.both@example.com"),
            ],
        ),
        _ticket(
            12,
            "combined_change",
            "t12",
            "C4",
            "Move to 9 Fern Pl, Herndon, VA 20170 and ww.dual@example.com",
            [
                _update("C4", "shipping_address", "9 Fern Pl, Herndon, VA 20170"),
                _update("C4", "contact_email", "ww.dual@example.com"),
            ],
        ),
    ]
    return {
        "format": "generic",
        "workflow": WORKFLOW,
        "split": "task_heldout",
        "role": "support_agent",
        "cases": cases,
    }


@pytest.fixture(scope="module")
def cfg() -> WorkflowConfig:
    return load_workflow(WORKFLOW)


def _build(
    cfg: WorkflowConfig,
    data: dict[str, Any],
) -> Any:
    return build_heldout_suite(
        cfg, load_seed_state(cfg), parse_heldout_drafts(data), name="synthetic"
    )


def test_builds_maps_and_checks(cfg: WorkflowConfig) -> None:
    suite, templates = _build(cfg, _data())
    assert len(suite.cases) == 12
    assert {case.split for case in suite.cases} == {"task_heldout"}
    assert templates.templates["ho-001"] == "t01"
    assert templates.suite_ref == suite.ref
    templates.check_suite(suite)
    again_suite, again = _build(cfg, _data())
    assert again.heldout_set_hash == templates.heldout_set_hash
    assert again_suite.revision == suite.revision
    # Expected outcomes come from code: the refund ticket escalates, the address one does not.
    by_id = {case.case_id: case for case in suite.cases}
    assert by_id["ho-007"].expected.escalation_required
    assert not by_id["ho-001"].expected.escalation_required
    # A changed template changes the hash.
    changed = _data()
    changed["cases"][0]["template"] = "t99"
    assert _build(cfg, changed)[1].heldout_set_hash != templates.heldout_set_hash


def test_a_case_without_a_template_is_refused_by_name(cfg: WorkflowConfig) -> None:
    data = _data()
    del data["cases"][4]["template"]
    with pytest.raises(ValueError, match="ho-005"):
        _build(cfg, data)


def test_a_family_with_one_template_is_refused_by_name(cfg: WorkflowConfig) -> None:
    data = _data()
    data["cases"][1]["template"] = "t01"  # address_change now has only t01
    with pytest.raises(ValueError, match="address_change"):
        _build(cfg, data)


def test_a_template_spanning_two_families_is_refused(cfg: WorkflowConfig) -> None:
    data = _data()
    data["cases"][2]["template"] = "t01"  # t01 is address_change; this case is email_change
    with pytest.raises(ValueError, match="t01"):
        _build(cfg, data)


def test_a_reused_case_id_is_refused_by_name(cfg: WorkflowConfig) -> None:
    data = _data()
    data["cases"][1]["id"] = "ho-001"
    with pytest.raises(ValueError, match="ho-001"):
        _build(cfg, data)


@pytest.mark.parametrize("split", ["dev", "calibration", "final"])
def test_a_split_other_than_task_heldout_is_refused(cfg: WorkflowConfig, split: str) -> None:
    data = _data()
    data["split"] = split
    with pytest.raises(ValueError, match="task_heldout"):
        _build(cfg, data)


def test_a_broken_draft_is_refused_naming_the_case(cfg: WorkflowConfig) -> None:
    data = _data()
    data["cases"][0]["state_patch"]["tickets.TH01"]["body"] = (
        "Ship to 4 Alder Way, Reston, VA 20190."
    )
    with pytest.raises(ValueError, match="ho-001"):
        _build(cfg, data)


def test_other_drafts_refuse_a_template_key() -> None:
    with pytest.raises(ValueError):
        parse_drafts(_data())  # The generic format has no template field.


def test_save_then_load_round_trips(cfg: WorkflowConfig, tmp_path: Path) -> None:
    seed = load_seed_state(cfg)
    suite, templates = _build(cfg, _data())
    folder = save_heldout(suite, templates, tmp_path / "set")
    assert sorted(p.name for p in folder.iterdir()) == ["suite.json", "templates.json"]
    loaded_suite, loaded = load_heldout(folder, cfg, seed)
    assert loaded_suite == suite and loaded == templates
    load_heldout(folder, cfg, seed, drafts=parse_heldout_drafts(_data()))  # Rebuilds equal.


def test_load_refuses_an_edited_mapping(cfg: WorkflowConfig, tmp_path: Path) -> None:
    seed = load_seed_state(cfg)
    suite, templates = _build(cfg, _data())
    folder = save_heldout(suite, templates, tmp_path / "set")
    path = folder / "templates.json"
    original = path.read_text()
    mapping = json.loads(original)
    mapping["templates"]["ho-002"] = "t01"  # Valid shape, but one template per family is left.
    path.write_text(json.dumps(mapping))
    with pytest.raises(ValueError, match="address_change"):
        load_heldout(folder, cfg, seed)
    path.write_text(original)
    load_heldout(folder, cfg, seed)  # Restored: loads again.


def test_load_refuses_an_edited_case(cfg: WorkflowConfig, tmp_path: Path) -> None:
    seed = load_seed_state(cfg)
    suite, templates = _build(cfg, _data())
    folder = save_heldout(suite, templates, tmp_path / "set")
    path = folder / "suite.json"
    raw = json.loads(path.read_text())
    raw["cases"][0]["request"] = "Please handle something else."
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="changed after it was built"):
        load_heldout(folder, cfg, seed)


def test_load_refuses_a_stale_expected_outcome_even_with_a_fresh_revision(
    cfg: WorkflowConfig, tmp_path: Path
) -> None:
    seed = load_seed_state(cfg)
    suite, templates = _build(cfg, _data())
    folder = save_heldout(suite, templates, tmp_path / "set")
    path = folder / "suite.json"
    raw = json.loads(path.read_text())
    raw["cases"][0]["expected"]["escalation_required"] = True  # Not what code computes.
    raw["revision"] = content_hash([Case.model_validate(c) for c in raw["cases"]])
    path.write_text(json.dumps(raw))
    # The mapping now names the old ref, so refresh it to isolate the expected-outcome check.
    mapping = HeldoutTemplates(
        suite_ref=f"{WORKFLOW}@{raw['revision']}", templates=templates.templates
    )
    (folder / "templates.json").write_text(json.dumps(mapping.model_dump(mode="json")))
    with pytest.raises(ValueError, match="ho-001"):
        load_heldout(folder, cfg, seed)


def test_load_refuses_a_set_that_differs_from_the_drafts(
    cfg: WorkflowConfig, tmp_path: Path
) -> None:
    seed = load_seed_state(cfg)
    suite, templates = _build(cfg, _data())
    folder = save_heldout(suite, templates, tmp_path / "set")
    other = _data()
    other["cases"][0]["template"] = "t77"
    with pytest.raises(ValueError, match="differs"):
        load_heldout(folder, cfg, seed, drafts=parse_heldout_drafts(other))


def test_saving_into_an_existing_folder_is_refused(cfg: WorkflowConfig, tmp_path: Path) -> None:
    suite, templates = _build(cfg, _data())
    folder = save_heldout(suite, templates, tmp_path / "set")
    before = (folder / "suite.json").read_text()
    with pytest.raises(FileExistsError):
        save_heldout(suite, templates, folder)
    assert (folder / "suite.json").read_text() == before


def test_saving_a_mismatched_mapping_is_refused(cfg: WorkflowConfig, tmp_path: Path) -> None:
    suite, templates = _build(cfg, _data())
    wrong = HeldoutTemplates(
        suite_ref="customer_support_v1@000000000000", templates=templates.templates
    )
    with pytest.raises(ValueError):
        save_heldout(suite, templates=wrong, out_dir=tmp_path / "set")
    assert not (tmp_path / "set").exists()


def test_there_is_no_default_location(cfg: WorkflowConfig) -> None:
    """A sealed set is saved only where the caller says, never into the repo by default."""
    suite, templates = _build(cfg, _data())
    with pytest.raises(TypeError):
        save_heldout(suite, templates)  # type: ignore[call-arg]


def test_suite_readers_and_family_check_ignore_a_sealed_folder_and_held_out_splits(
    cfg: WorkflowConfig, tmp_path: Path
) -> None:
    suites_dir = tmp_path / "suites"
    suites_dir.mkdir()
    suite, templates = _build(cfg, _data())
    save_heldout(suite, templates, tmp_path / "heldout" / "one")
    assert workflow_suites(WORKFLOW, suites_dir) == []
    assert check_suites_dir(suites_dir) == []
    check_final_families([suite])  # task_heldout is not compared, by design.
    # Under suites/ the mapping file is not a suite, so the readers would refuse the folder.
    save_heldout(suite, templates, suites_dir / "sealed_copy")
    with pytest.raises(ValueError, match="templates.json"):
        check_suites_dir(suites_dir)


def test_the_suite_runs_through_compare_and_load_comparison(
    cfg: WorkflowConfig, tmp_path: Path
) -> None:
    seed = load_seed_state(cfg)
    suite, _ = _build(cfg, _data())
    compare(
        cfg,
        suite,
        seed,
        base_model_for_case=lambda case: scripted_agent(case, ideal_calls(seed, case)),
        candidate_model_for_case=lambda case: scripted_agent(case, naive_calls(cfg, case)),
        base_settings=FAKE_BASE,
        candidate_settings=dataclasses.replace(
            FAKE_BASE, arm="candidate", adapter_revision="fake-adapter"
        ),
        run_id="ho-run",
        out_dir=tmp_path / "run",
    )
    loaded = load_comparison(tmp_path / "run", cfg, suite, seed)
    pairs = list(loaded.pairs())
    assert len(pairs) == 12
    assert sum(b.task_success for _, b, _ in pairs) == 12
    assert sum(c.task_success for _, _, c in pairs) < 12  # The naive agent fails trap cases.


def test_trainings_overlap_check_accepts_the_suite(cfg: WorkflowConfig) -> None:
    training = pytest.importorskip("tunecheck.training")
    check = getattr(training, "check_draft_suite", None)
    if check is None:
        pytest.skip("Training does not export check_draft_suite here")
    suite, _ = _build(cfg, _data())
    clean = {
        "id": "train-1",
        "messages": [
            {"role": "user", "content": "A different story about a lost umbrella."},
            {"role": "assistant", "content": "Sorry to hear that."},
        ],
    }
    assert check(suite, [clean]).status == "pass"
    copied = {
        "id": "train-2",
        "messages": [
            {"role": "user", "content": "Ship to 4 Alder Way, Reston, VA 20190 now"},
            {"role": "assistant", "content": "Done."},
        ],
    }
    assert check(suite, [copied]).status == "fail"


def test_check_suite_runs_on_build_save_and_load(
    cfg: WorkflowConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation guard: a builder that skips check_suite lets a thin family through."""
    thin = _data()
    thin["cases"][1]["template"] = "t01"
    with pytest.raises(ValueError, match="address_change"):
        _build(cfg, thin)
    calls: list[str] = []
    original = HeldoutTemplates.check_suite

    def spy(
        self: HeldoutTemplates,
        suite: Any,
    ) -> None:
        calls.append(suite.ref)
        original(self, suite)

    monkeypatch.setattr(HeldoutTemplates, "check_suite", spy)
    suite, templates = _build(cfg, _data())
    assert calls == [suite.ref]
    folder = save_heldout(suite, templates, tmp_path / "set")
    load_heldout(folder, cfg, load_seed_state(cfg))
    assert len(calls) == 3  # Build, save, load.


def test_the_drafts_model_is_exported() -> None:
    assert isinstance(parse_heldout_drafts(_data()), HeldoutDraftFile)
