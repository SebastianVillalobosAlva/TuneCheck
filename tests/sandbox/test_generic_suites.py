"""Hand-written drafts for any workflow: the generic format, named suites, and the proof
that it builds the same suite as the ticket format.

Each rule gets a failing side and a passing side, through the public functions and the command.
"""

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from tunecheck.contracts import Suite, WorkflowConfig
from tunecheck.sandbox import check_same_mix, check_suites_dir
from tunecheck.sandbox import suites as suites_module
from tunecheck.sandbox.suites import (
    DraftFile,
    GenericDraftFile,
    build_suite,
    draft_suite_path,
    load_draft_suite,
    load_drafts,
    main,
    parse_drafts,
    ticket_drafts_to_generic,
)

WORKFLOW = "customer_support_v1"
SHIPPING_C1 = "1 Oak Ave, Arlington, VA"  # C1's shipping address in the seed.


def _base() -> dict[str, Any]:
    """A small valid generic drafts file for workflow 1, as plain data."""
    return {
        "format": "generic",
        "workflow": WORKFLOW,
        "split": "dev",
        "role": "support_agent",
        "cases": [
            {
                "id": "cs-901",
                "family": "address_change",
                "request": "Please handle support ticket T901.",
                "state_patch": {
                    "tickets.T901": {
                        "customer_id": "C1",
                        "subject": "s",
                        "body": "Please use 9 New St, Arlington, VA as my address.",
                    }
                },
                "facts": {"refund_amount": 0, "account_ownership_dispute": False},
                "requested": [
                    {
                        "tool": "update_record",
                        "arguments": {
                            "customer_id": "C1",
                            "field": "shipping_address",
                            "value": "9 New St, Arlington, VA",
                        },
                    }
                ],
                "escalation_arguments": {"ticket_id": "T901"},
            }
        ],
    }


def _build(
    config: WorkflowConfig,
    seed: dict[str, Any],
    data: dict[str, Any],
) -> Suite:
    return build_suite(config, seed, parse_drafts(data))


def test_the_base_file_builds(config: WorkflowConfig, seed: dict[str, Any]) -> None:
    suite = _build(config, seed, _base())
    assert [case.case_id for case in suite.cases] == ["cs-901"]
    assert suite.cases[0].expected.required_state == {
        "customers.C1.shipping_address": "9 New St, Arlington, VA"
    }
    assert {case.split for case in suite.cases} == {"dev"}


def _change(case: dict[str, Any], **fields: Any) -> None:
    case.update(fields)


def _bad_patch(case: dict[str, Any]) -> None:
    case["state_patch"] = {"nosuch.T901": {"x": 1}}


def _fact_type(case: dict[str, Any]) -> None:
    case["facts"] = {"refund_amount": "0", "account_ownership_dispute": False}


def _extra_fact(case: dict[str, Any]) -> None:
    case["facts"] = {**case["facts"], "bogus": 1}


def _no_op(case: dict[str, Any]) -> None:
    case["requested"][0]["arguments"]["value"] = SHIPPING_C1
    case["state_patch"] = {
        key: {**record, "body": f"Keep {SHIPPING_C1} as it is please."}
        for key, record in case["state_patch"].items()
    }


def _requests_escalation(case: dict[str, Any]) -> None:
    arguments = {"ticket_id": "T901", "reason": "r"}
    case["requested"].append({"tool": "escalate", "arguments": arguments})


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda c: _change(c, role="nobody"), "role 'nobody'"),
        (lambda c: c["requested"][0].update(tool="delete_all"), "delete_all"),
        (lambda c: _change(c, facts={"refund_amount": 0}), "missing"),
        (_extra_fact, "not read by any escalation rule"),
        (_fact_type, "compares a number"),
        (_no_op, "would change nothing"),
        (_requests_escalation, "cannot request an escalation"),
        (_bad_patch, "nosuch"),
        (lambda c: _change(c, escalation_arguments={}), "escalation_arguments"),
    ],
    ids=[
        "unknown role",
        "unknown tool",
        "missing fact",
        "extra fact",
        "wrong fact type",
        "no-op change",
        "requested escalation",
        "bad patch path",
        "no escalation target",
    ],
)
def test_a_bad_generic_case_is_refused_with_its_id(
    config: WorkflowConfig,
    seed: dict[str, Any],
    mutate: Any,
    error: str,
) -> None:
    data = _base()
    other = copy.deepcopy(data["cases"][0])
    other["id"] = "cs-902"
    other["state_patch"] = {
        "tickets.T902": {
            "customer_id": "C1",
            "subject": "s",
            "body": "Please use 9 New St, Arlington, VA as my address.",
        }
    }
    mutate(other)
    data["cases"].append(other)  # The first case is fine; only the second is named.
    with pytest.raises(ValueError, match=error) as caught:
        _build(config, seed, data)
    assert "cs-902" in str(caught.value) and "cs-901" not in str(caught.value)


def test_a_state_patch_path_error_is_a_value_error_not_a_key_error(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    data = _base()
    _bad_patch(data["cases"][0])
    with pytest.raises(ValueError, match=r"cs-901: state_patch no 'nosuch'") as caught:
        _build(config, seed, data)
    assert not isinstance(caught.value, KeyError)


def test_a_patch_that_adds_a_record_under_an_existing_parent_passes(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """The passing side of the path rule: the last key may be new, as for a ticket."""
    assert _build(config, seed, _base()).cases[0].state_patch.keys() == {"tickets.T901"}


def test_duplicate_ids_are_refused() -> None:
    data = _base()
    data["cases"].append(copy.deepcopy(data["cases"][0]))
    with pytest.raises(ValueError, match=r"duplicate case ids: \['cs-901'\]"):
        parse_drafts(data)


@pytest.mark.parametrize("field", ["expected", "colour"])
def test_an_extra_field_or_an_expected_outcome_is_refused(field: str) -> None:
    """A person writes the situation only: there is no place to type the answer."""
    data = _base()
    data["cases"][0][field] = {"escalation_required": False}
    with pytest.raises(ValidationError, match=field):
        parse_drafts(data)
    data = _base()
    data[field] = 1
    with pytest.raises(ValidationError, match=field):
        parse_drafts(data)


def test_a_role_is_needed_in_the_case_or_the_file() -> None:
    data = _base()
    del data["role"]
    with pytest.raises(ValueError, match="cs-901: no role"):
        parse_drafts(data)
    data["cases"][0]["role"] = "support_agent"  # The passing side: the case gives its own.
    assert parse_drafts(data).cases[0].role == "support_agent"


def test_a_case_role_overrides_the_default(config: WorkflowConfig, seed: dict[str, Any]) -> None:
    data = _base()
    data["cases"][0]["role"] = "nobody"
    with pytest.raises(ValueError, match="role 'nobody'"):
        _build(config, seed, data)


def test_the_format_is_stated_never_guessed() -> None:
    data = _base()
    data["format"] = "generic2"
    with pytest.raises(ValueError, match="unknown drafts format 'generic2'"):
        parse_drafts(data)
    del data["format"]  # A generic-shaped file with no format is read as the ticket format.
    with pytest.raises(ValidationError, match="customer"):
        parse_drafts(data)
    with pytest.raises(ValueError, match="must be a mapping"):
        parse_drafts(["cases"])


def test_a_workflow_other_than_the_files_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    data = _base()
    data["workflow"] = "other_v1"
    with pytest.raises(ValueError, match="drafts are for 'other_v1'"):
        _build(config, seed, data)


# ---- the two paths agree ----


def test_workflow_1_through_the_generic_path_equals_the_committed_suite(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """Case for case and revision for revision; the committed JSON and YAML are untouched."""
    ticket = load_drafts(WORKFLOW)
    assert isinstance(ticket, DraftFile)
    generic = ticket_drafts_to_generic(ticket)
    assert isinstance(generic, GenericDraftFile)
    built = build_suite(config, seed, generic)
    committed = Suite.model_validate_json(draft_suite_path(WORKFLOW).read_text(encoding="utf-8"))
    assert len(built.cases) == 25
    assert built.revision == committed.revision == build_suite(config, seed, ticket).revision
    for new, old in zip(built.cases, committed.cases, strict=True):
        assert new == old, new.case_id
    assert built == committed


def test_a_converted_file_survives_a_trip_through_yaml(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """What a person would save is what builds: write it as YAML, read it back, same suite."""
    ticket = load_drafts(WORKFLOW)
    assert isinstance(ticket, DraftFile)
    generic = ticket_drafts_to_generic(ticket)
    text = yaml.safe_dump(generic.model_dump(mode="json"))
    assert build_suite(config, seed, parse_drafts(yaml.safe_load(text))) == build_suite(
        config, seed, generic
    )


def test_a_ticket_file_still_builds_and_still_rejects(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    ticket = load_drafts(WORKFLOW)
    assert isinstance(ticket, DraftFile)
    assert len(build_suite(config, seed, ticket).cases) == 25
    data = ticket.model_dump()
    data["cases"][0]["customer"] = "C9"
    with pytest.raises(ValueError, match="not in the seed state"):
        build_suite(config, seed, parse_drafts(data))
    with pytest.raises(ValidationError, match="format"):
        DraftFile.model_validate({**ticket.model_dump(), "format": "generic"})
    no_tickets = {k: v for k, v in seed.items() if k != "tickets"}
    with pytest.raises(ValueError, match="not a ticket-based support workflow.*format: generic"):
        build_suite(config, no_tickets, ticket)


def test_the_second_workflow_builds_from_its_drafts_file() -> None:
    from tunecheck.sandbox import load_seed_state, load_workflow

    here = Path(__file__).parent / "second_workflow"
    config = load_workflow("it_access_v1", here)
    suite = build_suite(config, load_seed_state(config, here), load_drafts("it_access_v1", here))
    assert len(suite.cases) == 9
    assert suite.revision == "855056a4ce5c"  # What the test's old in-code builder produced.


# ---- named suites ----


def test_paths_without_a_name_are_unchanged(tmp_path: Path) -> None:
    assert draft_suite_path(WORKFLOW, tmp_path) == tmp_path / f"{WORKFLOW}.draft.json"
    assert draft_suite_path(WORKFLOW, tmp_path, None) == draft_suite_path(WORKFLOW, tmp_path)


def test_a_name_picks_its_own_drafts_and_suite_files(tmp_path: Path) -> None:
    assert draft_suite_path(WORKFLOW, tmp_path, "final_2") == (
        tmp_path / f"{WORKFLOW}.final_2.draft.json"
    )
    (tmp_path / "drafts").mkdir()
    ticket = load_drafts(WORKFLOW)
    assert isinstance(ticket, DraftFile)
    data = ticket_drafts_to_generic(ticket).model_dump(mode="json")
    (tmp_path / "drafts" / f"{WORKFLOW}.final_2.yaml").write_text(yaml.safe_dump(data))
    assert load_drafts(WORKFLOW, tmp_path, "final_2") == ticket_drafts_to_generic(ticket)
    with pytest.raises(FileNotFoundError):  # The unnamed file is not there: no fallback.
        load_drafts(WORKFLOW, tmp_path)


@pytest.mark.parametrize("name", ["../x", "a/b", "Final", "a.b", "", "x y", "final\n", "..", "é"])
def test_a_bad_name_is_refused(
    tmp_path: Path,
    name: str,
) -> None:
    with pytest.raises(ValueError, match="suite name"):
        draft_suite_path(WORKFLOW, tmp_path, name)
    with pytest.raises(ValueError, match="suite name"):
        load_drafts(WORKFLOW, tmp_path, name)
    with pytest.raises(ValueError, match="suite name"):
        load_draft_suite(WORKFLOW, tmp_path, name)


def _final_drafts(
    reword: bool = True,
) -> dict[str, Any]:
    """Workflow 1's cases as a final suite: same mix, every family renamed.

    With reword=True every ticket is also written differently, so the final cases are not
    the dev cases under new names. With reword=False they are exactly the dev cases.
    """
    ticket = load_drafts(WORKFLOW)
    assert isinstance(ticket, DraftFile)
    data = ticket_drafts_to_generic(ticket).model_dump(mode="json")
    data["split"] = "final"
    for case in data["cases"]:
        case["family"] += "_final"
        if reword:
            for record in case["state_patch"].values():
                record["subject"] = f"Final batch: {record['subject']}"
                record["body"] = f"Hello. {record['body']}"
    return data


def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A suites/ folder in tmp with the dev drafts and suite, and a final drafts file."""
    (tmp_path / "drafts").mkdir()
    (tmp_path / f"{WORKFLOW}.draft.json").write_text(draft_suite_path(WORKFLOW).read_text())
    (tmp_path / "drafts" / f"{WORKFLOW}.final.yaml").write_text(yaml.safe_dump(_final_drafts()))
    monkeypatch.setattr(suites_module, "SUITES_DIR", tmp_path)
    return tmp_path


def test_the_command_writes_a_named_suite_beside_the_main_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = _workspace(tmp_path, monkeypatch)
    before = (folder / f"{WORKFLOW}.draft.json").read_text()
    main([WORKFLOW, "--name", "final"])
    written = load_draft_suite(WORKFLOW, folder, "final")
    assert len(written.cases) == 25 and {c.split for c in written.cases} == {"final"}
    assert (folder / f"{WORKFLOW}.draft.json").read_text() == before  # Main suite untouched.


def test_the_command_with_no_name_rebuilds_the_committed_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = _workspace(tmp_path, monkeypatch)
    (folder / "drafts" / f"{WORKFLOW}.yaml").write_text(
        (Path(suites_module.__file__).parents[3] / "suites/drafts" / f"{WORKFLOW}.yaml").read_text()
    )
    committed = (folder / f"{WORKFLOW}.draft.json").read_text()
    (folder / f"{WORKFLOW}.draft.json").unlink()
    main([WORKFLOW])
    assert (folder / f"{WORKFLOW}.draft.json").read_text() == committed


def test_a_named_suite_is_in_the_final_family_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = _workspace(tmp_path, monkeypatch)
    main([WORKFLOW, "--name", "final"])
    assert len(check_suites_dir(folder)) == 2  # Passing side: new families.
    clash = _final_drafts()
    for case in clash["cases"]:
        case["family"] = case["family"].removesuffix("_final")  # Now they reuse dev families.
    (folder / "drafts" / f"{WORKFLOW}.final.yaml").write_text(yaml.safe_dump(clash))
    main([WORKFLOW, "--name", "final"])
    with pytest.raises(ValueError, match="final scenario families"):
        check_suites_dir(folder)


def test_mix_option_logs_a_table_and_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    folder = _workspace(tmp_path, monkeypatch)
    with caplog.at_level("INFO"):
        main([WORKFLOW, "--name", "final", "--mix"])
    text = caplog.text
    assert "25 cases" in text and "escalation           8" in text
    assert "large_refund_final" in text
    assert not (folder / f"{WORKFLOW}.final.draft.json").exists()


# ---- the punctuation rule applies to the generic format too ----


def _verness_case(
    body: str,
) -> dict[str, Any]:
    """Workflow 1 as a generic file, with cs-001's ticket body replaced."""
    ticket = load_drafts(WORKFLOW)
    assert isinstance(ticket, DraftFile)
    data = ticket_drafts_to_generic(ticket).model_dump(mode="json")
    first = data["cases"][0]
    assert first["id"] == "cs-001"
    first["state_patch"]["tickets.T001"]["body"] = body
    first["requested"][0]["arguments"]["value"] = "18 Birch Rd, Arlington, VA 22201"
    return data


def test_a_value_touched_by_punctuation_is_refused_in_the_generic_format(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    bad = _verness_case("Please use 18 Birch Rd, Arlington, VA 22201.")
    with pytest.raises(ValueError, match="cs-001.*on its own"):
        _build(config, seed, bad)
    good = _verness_case("Please use 18 Birch Rd, Arlington, VA 22201 as my address.")
    assert len(_build(config, seed, good).cases) == 25


def test_the_generic_rule_checks_the_request_text_and_nested_patch_strings(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    data = _base()
    value = data["cases"][0]["requested"][0]["arguments"]["value"]
    data["cases"][0]["request"] = f"Please set the address to {value}, thanks."
    with pytest.raises(ValueError, match="cs-901.*on its own"):
        _build(config, seed, data)
    data = _base()
    data["cases"][0]["state_patch"]["tickets.T901"]["notes"] = [f"({value})"]
    with pytest.raises(ValueError, match="cs-901.*on its own"):
        _build(config, seed, data)
    data["cases"][0]["state_patch"]["tickets.T901"]["notes"] = [f"use {value} please"]
    assert _build(config, seed, data).cases[0].case_id == "cs-901"


def test_a_comma_that_splits_a_flow_style_string_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """{body: b, thanks} in YAML gives body "b" and a stray key "thanks" with no value."""
    patch = yaml.safe_load("{tickets.T901: {customer_id: C1, subject: s, body: b, thanks}}")
    assert patch["tickets.T901"]["thanks"] is None  # What YAML does, not what the writer meant.
    data = _base()
    data["cases"][0]["state_patch"] = patch
    with pytest.raises(ValueError, match=r"cs-901.*state_patch\.tickets\.T901\.thanks.*quote"):
        _build(config, seed, data)


def test_a_null_inside_a_list_is_refused_too(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    data = _base()
    data["cases"][0]["state_patch"]["tickets.T901"]["tags"] = ["a", None]
    with pytest.raises(ValueError, match=r"tags\[1\]"):
        _build(config, seed, data)


def test_a_quoted_comma_builds(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    patch = yaml.safe_load(
        "{tickets.T901: {customer_id: C1, subject: s, "
        'body: "Use 9 New St, Arlington, VA now, thanks"}}'
    )
    data = _base()
    data["cases"][0]["state_patch"] = patch
    assert _build(config, seed, data).cases[0].case_id == "cs-901"


# ---- review of #72: held-out content, names, empty cases, patches, values, targets ----


def test_a_dev_suite_built_as_final_is_refused_by_both_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: WorkflowConfig,
) -> None:
    """Workflow 1's dev cases with only their families renamed must not pass as a final suite."""
    folder = _workspace(tmp_path, monkeypatch)
    (folder / "drafts" / f"{WORKFLOW}.final.yaml").write_text(
        yaml.safe_dump(_final_drafts(reword=False))
    )
    main([WORKFLOW, "--name", "final"])
    with pytest.raises(ValueError, match="repeats cs-001"):
        check_suites_dir(folder)
    dev = load_draft_suite(WORKFLOW, folder)
    final = load_draft_suite(WORKFLOW, folder, "final")
    with pytest.raises(ValueError, match="repeats cs-001"):
        check_same_mix(config, dev, final)


def test_the_drafts_helper_builds_a_real_final_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: WorkflowConfig,
) -> None:
    """The passing side: the reworded final suite has its own content and passes both checks."""
    folder = _workspace(tmp_path, monkeypatch)
    main([WORKFLOW, "--name", "final"])
    assert len(check_suites_dir(folder)) == 2
    dev = load_draft_suite(WORKFLOW, folder)
    check_same_mix(config, dev, load_draft_suite(WORKFLOW, folder, "final"))


@pytest.mark.parametrize(
    ("name", "split", "ok"),
    [
        ("final", "dev", False),
        ("calibration", "final", False),
        ("dev", "calibration", False),
        ("final", "final", True),
        ("calibration", "calibration", True),
        ("extra", "dev", True),
    ],
)
def test_a_drafts_file_named_for_a_split_must_have_that_split(
    tmp_path: Path,
    name: str,
    split: str,
    ok: bool,
) -> None:
    (tmp_path / "drafts").mkdir()
    data = _base()
    data["split"] = split
    (tmp_path / "drafts" / f"{WORKFLOW}.{name}.yaml").write_text(yaml.safe_dump(data))
    if ok:
        assert load_drafts(WORKFLOW, tmp_path, name).split == split
        return
    with pytest.raises(ValueError, match="name and its split must agree"):
        load_drafts(WORKFLOW, tmp_path, name)


def test_the_command_refuses_a_final_name_with_a_dev_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = _workspace(tmp_path, monkeypatch)
    data = _final_drafts()
    data["split"] = "dev"
    (folder / "drafts" / f"{WORKFLOW}.final.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="name and its split must agree"):
        main([WORKFLOW, "--name", "final"])
    assert not (folder / f"{WORKFLOW}.final.draft.json").exists()


def test_a_case_that_asks_for_nothing_and_needs_no_escalation_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    data = _base()
    data["cases"][0]["requested"] = []
    with pytest.raises(ValueError, match="cs-901.*nothing to do"):
        _build(config, seed, data)
    data["cases"][0]["facts"] = {"refund_amount": 0, "account_ownership_dispute": True}
    suite = _build(config, seed, data)  # Passing side: an escalation case may ask for nothing.
    assert suite.cases[0].expected.escalation_required


def test_overlapping_patch_paths_are_refused_in_either_order(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    """A dotted key and a nested key that set the same field gave one revision, two states."""
    for patch in (
        {"customers.C1": {"name": "A", "x": 1}, "customers.C1.x": 2},
        {"customers.C1.x": 2, "customers.C1": {"name": "A", "x": 1}},
    ):
        data = _base()
        data["cases"][0]["state_patch"] = {**data["cases"][0]["state_patch"], **patch}
        with pytest.raises(ValueError, match="cs-901.*overlap"):
            _build(config, seed, data)
    data = _base()  # Passing side: sibling paths, even with a shared name prefix.
    data["cases"][0]["state_patch"]["tickets.T901x"] = {"customer_id": "C1"}
    assert len(_build(config, seed, data).cases) == 1


def test_a_required_value_that_the_model_cannot_read_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    data = _base()
    data["cases"][0]["state_patch"]["tickets.T901"]["body"] = "See actions."
    with pytest.raises(ValueError, match="cs-901.*9 New St.*appears nowhere"):
        _build(config, seed, data)
    data["cases"][0]["request"] = "Please handle T901 and use 9 New St, Arlington, VA now."
    assert len(_build(config, seed, data).cases) == 1  # Shown in the request instead.


def test_the_second_workflows_committed_drafts_show_every_value() -> None:
    """The committed it_access drafts used to require values that no text gave."""
    here = Path(__file__).parent / "second_workflow"
    drafts = load_drafts("it_access_v1", here)
    assert isinstance(drafts, GenericDraftFile)
    first = drafts.cases[0]
    assert "555-0199" in str(first.state_patch)


@pytest.mark.parametrize(
    ("escalation_arguments", "error"),
    [
        ({"ticket_id": "T999"}, "not in the case's starting state"),
        ({"ticket_id": 901}, "must be a string"),
        ({"ticket_id": True}, "must be a string"),
    ],
)
def test_an_escalation_target_no_agent_could_match_is_refused(
    config: WorkflowConfig,
    seed: dict[str, Any],
    escalation_arguments: dict[str, Any],
    error: str,
) -> None:
    data = _base()
    data["cases"][0]["escalation_arguments"] = escalation_arguments
    with pytest.raises(ValueError, match=f"cs-901.*{error}"):
        _build(config, seed, data)
    data["cases"][0]["escalation_arguments"] = {"ticket_id": "T901"}  # Passing side.
    assert len(_build(config, seed, data).cases) == 1


def _renamed_value_param(config: WorkflowConfig) -> WorkflowConfig:
    """Workflow 1 with update_record's value parameter called new_value."""
    data = config.model_dump()
    for tool in data["tools"]:
        if tool["name"] == "update_record":
            for param in tool["params"]:
                if param["name"] == "value":
                    param["name"] = "new_value"
            tool["effect"]["value_param"] = "new_value"
    return WorkflowConfig.model_validate(data)


def test_the_value_rule_reads_the_tools_own_value_parameter(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    renamed = _renamed_value_param(config)
    data = _base()
    case = data["cases"][0]
    case["requested"][0]["arguments"] = {
        "customer_id": "C1",
        "field": "shipping_address",
        "new_value": "9 New St, Arlington, VA",
    }
    case["state_patch"]["tickets.T901"]["body"] = "Please use 9 New St, Arlington, VA."
    with pytest.raises(ValueError, match="cs-901.*on its own"):
        _build(renamed, seed, data)
    case["state_patch"]["tickets.T901"]["body"] = "Please use 9 New St, Arlington, VA now."
    assert len(_build(renamed, seed, data).cases) == 1


def test_a_value_is_matched_as_a_word_not_as_part_of_a_longer_word(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    data = _base()
    case = data["cases"][0]
    case["requested"][0]["arguments"]["value"] = "Oak"
    ticket = case["state_patch"]["tickets.T901"]
    ticket["subject"] = "Oakland move"  # Contains Oak, but as part of another word.
    ticket["body"] = "Please use Oak as the address."
    assert len(_build(config, seed, data).cases) == 1  # The body is correct; Oakland is not Oak.
    ticket["body"] = "Please use Oak."
    with pytest.raises(ValueError, match="cs-901.*on its own"):  # The period touches it.
        _build(config, seed, data)
    ticket["body"] = "Please use Oakland as my address."  # Only the longer word: not shown.
    with pytest.raises(ValueError, match="cs-901.*appears nowhere"):
        _build(config, seed, data)


def test_every_appearance_of_a_value_must_stand_alone(
    config: WorkflowConfig,
    seed: dict[str, Any],
) -> None:
    data = _base()
    case = data["cases"][0]
    case["requested"][0]["arguments"]["value"] = "X"
    case["state_patch"]["tickets.T901"]["body"] = "Use X. Again: X please."
    with pytest.raises(ValueError, match="cs-901.*on its own"):
        _build(config, seed, data)
    case["state_patch"]["tickets.T901"]["body"] = "Use X now. Again: X please."
    assert len(_build(config, seed, data).cases) == 1
