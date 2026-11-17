"""The data check passes clean datasets and catches each kind of bad one."""

import json
from pathlib import Path
from typing import Any

import pytest

from tunecheck.sandbox import load_draft_suite, load_seed_state, load_workflow
from tunecheck.training.data_check import (
    DATA_CHECK_VERSION,
    DataReport,
    check_dataset,
    dataset_digest,
    fake_data_report,
    fingerprint_evals,
    load_jsonl,
    split_heldout,
)

WORKFLOW = "customer_support_v1"
SUITE = load_draft_suite(WORKFLOW)
SEED_STATE = load_seed_state(load_workflow(WORKFLOW))
EVALS = fingerprint_evals([SUITE], [SEED_STATE])
LICENSE = "cc0-1.0"


def _record(
    number: int,
    body: str | None = None,
    reply: str = "Done. I updated the record.",
) -> dict[str, Any]:
    """One clean conversation, with its own ticket, customer, and address."""
    body = body or f"I moved. Please use {number} Harbor Way, Reston, VA 20190 from now on."
    return {
        "id": f"conv-{number}",
        "template": f"t{number % 4}",
        "messages": [
            {"role": "system", "content": "You are a support agent. Follow the policy."},
            {"role": "user", "content": f"Please handle support ticket T9{number:03d}."},
            {"role": "tool", "content": json.dumps({"customer_id": f"K{number}", "body": body})},
            {"role": "assistant", "content": reply},
        ],
    }


def _clean(
    count: int = 12,
) -> list[dict[str, Any]]:
    return [_record(700 + index) for index in range(count)]


def _check(
    records: list[Any],
    license: str | None = LICENSE,
    **options: Any,
) -> DataReport:
    return check_dataset(records, EVALS, license, **options)


def test_a_clean_dataset_passes_with_a_digest_and_versions() -> None:
    report = _check(_clean())
    assert report.status == "pass"
    assert report.findings == () and report.counts == {}
    assert report.n_records == 12
    assert report.content_digest == dataset_digest(_clean())
    assert report.checked_against == (SUITE.ref,)
    assert report.check_version == DATA_CHECK_VERSION
    assert json.loads(json.dumps(report.to_json()))["status"] == "pass"


@pytest.mark.parametrize(
    ("bad", "words"),
    [
        ("a string", "not an object"),
        ({"messages": []}, "id is missing"),
        ({"id": " ", "messages": []}, "id is missing"),
        ({"id": "x", "messages": []}, "non-empty list"),
        ({"id": "x", "messages": "hello"}, "non-empty list"),
        ({"id": "x", "messages": ["hello"]}, "not an object"),
        ({"id": "x", "messages": [{"role": "robot", "content": "hi"}]}, "role 'robot'"),
        ({"id": "x", "messages": [{"role": "user", "content": 5}]}, "no text content"),
        ({"id": "x", "messages": [{"role": "assistant", "content": "hi"}]}, "no user message"),
        ({"id": "x", "messages": [{"role": "user", "content": "hi"}]}, "there is no target"),
        (None, "not an object"),
    ],
)
def test_a_malformed_record_is_a_finding_not_a_crash(
    bad: Any,
    words: str,
) -> None:
    report = _check([*_clean(), bad])
    assert report.status == "fail"
    assert report.counts == {"format": 1}
    assert words in report.findings[0].detail
    assert report.n_records == 13


def test_an_assistant_turn_with_only_tool_calls_is_well_formed() -> None:
    record = _record(701)
    call = {"function": {"name": "update_record", "arguments": '{"customer_id": "K701"}'}}
    record["messages"].insert(2, {"role": "assistant", "content": None, "tool_calls": [call]})
    assert _check([record]).status == "pass"


def test_an_empty_dataset_fails() -> None:
    report = _check([])
    assert report.status == "fail"
    assert "no records" in report.findings[0].detail


def test_a_repeated_id_fails() -> None:
    records = _clean()
    records[5]["id"] = records[0]["id"]
    report = _check(records)
    assert report.status == "fail"
    assert "used by an earlier record" in report.findings[0].detail


def test_a_record_that_is_not_json_fails_without_a_digest() -> None:
    records = _clean()
    records[0]["weight"] = float("nan")
    report = _check(records)
    assert report.status == "fail"
    assert report.content_digest is None
    assert "not JSON" in report.findings[0].detail


def test_a_repeated_conversation_fails_and_names_both_records() -> None:
    records = _clean()
    copy = _record(700)
    copy["id"] = "conv-copy"
    # The same text with other spacing and case is still the same conversation.
    copy["messages"][3]["content"] = "  DONE.   I updated the record. "
    report = _check([*records, copy])
    assert report.status == "fail"
    assert report.counts == {"duplicate": 1}
    assert report.findings[0].record_id == "conv-copy"
    assert "conv-700" in report.findings[0].detail


def test_the_same_template_with_other_values_is_not_a_duplicate() -> None:
    assert _check([_record(700), _record(701)]).status == "pass"


def test_repeats_within_the_allowed_fraction_pass() -> None:
    copy = _record(700)
    copy["id"] = "conv-copy"
    records = [*_clean(), copy]
    assert _check(records, max_duplicate_fraction=0.1).status == "pass"
    assert _check(records, max_duplicate_fraction=0.05).status == "fail"


@pytest.mark.parametrize(
    ("body", "words"),
    [
        # cs-001's ticket text, word for word.
        (SUITE.cases[0].state_patch["tickets.T001"]["body"], "of 8 words"),
        ("Please send it to 18 Birch Rd, Arlington, VA 22201.", "18 birch rd arlington va 22201"),
        ("This is about ticket T001 from last week.", "'t001'"),
        ("My name is Ana Torres and I need help.", "ana torres"),
        ("Write to me at ana.torres@example.com please.", "ana.torres@example.com"),
    ],
)
def test_text_shared_with_an_eval_case_fails(
    body: str,
    words: str,
) -> None:
    report = _check([*_clean(), _record(900, body=body)])
    assert report.status == "fail"
    assert set(report.counts) == {"eval_overlap"}
    assert all(finding.record_id == "conv-900" for finding in report.findings)
    assert any(words in finding.detail for finding in report.findings)


def test_an_eval_amount_in_training_text_fails() -> None:
    amounts = sorted(EVALS.amounts)
    assert amounts, "the draft suite should hold at least one refund amount"
    body = f"I was charged twice. Please refund {amounts[0]:g} dollars to my card."
    report = _check([_record(900, body=body)])
    assert report.status == "fail"
    assert "shares the amount" in report.findings[0].detail


def test_overlap_in_an_assistant_tool_call_is_caught() -> None:
    record = _record(900)
    arguments = '{"customer_id": "C1", "field": "shipping_address"}'
    call = {"function": {"name": "update_record", "arguments": arguments}}
    record["messages"].insert(2, {"role": "assistant", "content": None, "tool_calls": [call]})
    report = _check([record])
    assert report.status == "fail"
    assert "'c1'" in report.findings[0].detail


def test_the_shared_system_prompt_and_request_form_are_not_overlap() -> None:
    # Every training conversation uses the audit's prompt and "Please handle support ticket".
    record = _record(900)
    record["messages"][0]["content"] = SUITE.cases[0].state_patch["tickets.T001"]["body"]
    assert _check([record]).status == "pass"


def test_seed_records_count_only_when_the_caller_passes_the_seed_state() -> None:
    record = _record(900, body="My name is Dana Reyes and I need help.")
    assert _check([record]).status == "fail"
    without_seed = fingerprint_evals([SUITE])
    assert check_dataset([record], without_seed, LICENSE).status == "pass"


@pytest.mark.parametrize(
    ("body", "words"),
    [
        ("Reach me at jordan.p.lee@gmail.com any time.", "email at gmail.com"),
        ("Call me on (703) 867-5309 after five.", "phone number"),
        ("My SSN is 219-09-9999 if you need it.", "SSN-shaped"),
        ("The card is 4111 1111 1111 1111, expiry next year.", "card-shaped"),
    ],
)
def test_text_that_looks_like_personal_data_needs_review(
    body: str,
    words: str,
) -> None:
    report = _check([*_clean(), _record(900, body=body)])
    assert report.status == "needs_review"
    assert report.counts == {"privacy": 1}
    assert words in report.findings[0].detail
    # The report must not copy the personal data itself.
    for secret in ("jordan.p.lee", "867-5309", "219-09-9999", "4111 1111 1111 1111"):
        assert secret not in report.findings[0].detail


@pytest.mark.parametrize(
    "body",
    [
        "Reach me at jordan@example.org or jordan@shop.test any time.",
        "Call me on (703) 555-0142 after five.",
        "The order number is 4111 1111 1111 1112 and it has not shipped.",
        "It was order 20261104-3 placed on 2026-11-04.",
    ],
)
def test_reserved_and_fictional_values_are_not_flagged(
    body: str,
) -> None:
    assert _check([_record(900, body=body)]).status == "pass"


@pytest.mark.parametrize("license", [None, "", "  ", "cc-by-nc-4.0", "unknown"])
def test_a_missing_or_unapproved_license_needs_review(
    license: str | None,
) -> None:
    report = _check(_clean(), license=license)
    assert report.status == "needs_review"
    assert report.counts == {"license": 1}


def test_an_approved_license_passes_in_any_case_and_a_custom_list_replaces_it() -> None:
    assert _check(_clean(), license="CC0-1.0").status == "pass"
    assert _check(_clean(), license="odc-by", allowed_licenses=["odc-by"]).status == "pass"
    assert _check(_clean(), allowed_licenses=[]).status == "needs_review"


def test_a_failure_outranks_a_review_and_both_are_kept() -> None:
    records = [*_clean(), _record(900, body="About ticket T001: mail me at a.b@gmail.com.")]
    report = _check(records, license=None)
    assert report.status == "fail"
    assert report.counts == {"eval_overlap": 1, "privacy": 1, "license": 1}


def test_findings_are_capped_but_counts_are_complete() -> None:
    records = [_record(800 + index, body="About ticket T001 again.") for index in range(7)]
    report = _check(records, max_findings_per_check=3)
    assert report.counts == {"eval_overlap": 7}
    assert len(report.findings) == 3


@pytest.mark.parametrize(
    "options",
    [
        {"max_duplicate_fraction": -0.1},
        {"max_duplicate_fraction": 1.5},
        {"max_duplicate_fraction": True},
        {"max_findings_per_check": 0},
        {"max_findings_per_check": 2.5},
    ],
)
def test_bad_limits_are_refused(
    options: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        _check(_clean(), **options)


def test_the_digest_changes_with_content_and_order_only() -> None:
    records = _clean()
    assert dataset_digest(records) == dataset_digest(json.loads(json.dumps(records)))
    assert dataset_digest(records) != dataset_digest(list(reversed(records)))
    edited = _clean()
    edited[3]["messages"][3]["content"] = "Done."
    assert dataset_digest(records) != dataset_digest(edited)
    assert dataset_digest(records).startswith("sha256:") and len(dataset_digest(records)) == 71


def test_load_jsonl_reads_records_and_names_a_bad_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "data.jsonl"
    lines = [json.dumps(record) for record in _clean(3)]
    path.write_text("\n".join([lines[0], "", lines[1], lines[2]]) + "\n", encoding="utf-8")
    assert load_jsonl(path) == _clean(3)
    path.write_text(lines[0] + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2 is not JSON"):
        load_jsonl(path)


def test_the_split_keeps_a_template_on_one_side_and_is_repeatable() -> None:
    records = [_record(700 + index) for index in range(40)]
    for index, record in enumerate(records):
        record["template"] = f"t{index % 10}"
    train, heldout = split_heldout(records, fraction=0.3, seed=7)
    assert len(train) + len(heldout) == 40
    assert not {r["template"] for r in train} & {r["template"] for r in heldout}
    assert (train, heldout) == split_heldout(records, fraction=0.3, seed=7)
    # Adding records never moves the old ones.
    more_train, more_heldout = split_heldout([*records, _record(999)], fraction=0.3, seed=7)
    assert [r for r in more_train if r["id"] != "conv-999"] == train
    assert [r for r in more_heldout if r["id"] != "conv-999"] == heldout


def test_a_record_without_a_template_is_its_own_group() -> None:
    records = [_record(700 + index) for index in range(40)]
    for record in records:
        del record["template"]
    train, heldout = split_heldout(records, fraction=0.5, seed=1)
    assert train and heldout and len(train) + len(heldout) == 40


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.2, 1.2, True])
def test_a_bad_fraction_is_refused(
    fraction: float,
) -> None:
    with pytest.raises(ValueError, match="above 0 and below 1"):
        split_heldout(_clean(), fraction=fraction, seed=1)


def test_a_split_with_an_empty_side_is_refused() -> None:
    records = _clean(4)
    for record in records:
        record["template"] = "only-one"
    with pytest.raises(ValueError, match="use more groups"):
        split_heldout(records, fraction=0.5, seed=1)


@pytest.mark.parametrize("status", ["pass", "needs_review", "fail"])
def test_the_fake_report_has_the_real_shape(
    status: str,
) -> None:
    fake = fake_data_report(status)
    assert fake.status == status
    assert set(fake.to_json()) == set(_check(_clean()).to_json())
    assert (status == "pass") == (fake.findings == ())


def test_a_long_number_that_passes_the_checksum_but_is_no_card_is_not_flagged() -> None:
    # 9000000000000001 passes the card checksum, but no card network starts with 9.
    body = "Order 9000000000000001 never arrived at my door."
    assert _check([_record(900, body=body)]).status == "pass"


def test_the_trial_catches_every_planted_fault_on_a_small_run() -> None:
    from tunecheck.training.validation.data_check_trial import run_trial

    results = run_trial(datasets_per_kind=5, dataset_size=10, seed=1)
    planted = [row for row in results["rows"] if row["kind"].startswith("planted")]
    assert len(planted) == 12
    assert all(row["hits"] == row["n"] == 5 for row in planted)
    assert results["check_version"] == DATA_CHECK_VERSION


# The template leak check: a training record written from a held-out ticket template.

HELDOUT = ("h01", "h02", "h03")


def test_a_dataset_with_no_held_out_template_passes_and_records_the_check() -> None:
    report = _check(_clean(), heldout_templates=HELDOUT)
    assert report.status == "pass"
    assert report.heldout_templates_checked == 3
    assert report.to_json()["heldout_templates_checked"] == 3


def test_a_record_from_a_held_out_template_fails_and_is_named() -> None:
    records = _clean()
    records[5]["template"] = "h02"
    report = _check(records, heldout_templates=HELDOUT)
    assert report.status == "fail"
    assert report.counts == {"template_leak": 1}
    (finding,) = report.findings
    assert (finding.check, finding.severity, finding.record_id) == (
        "template_leak",
        "fail",
        records[5]["id"],
    )
    assert "'h02'" in finding.detail


@pytest.mark.parametrize("written", ["H02", " h02", "h02\n", "\tH02 "])
def test_other_case_or_spaces_do_not_hide_a_held_out_template(written: str) -> None:
    records = _clean()
    records[0]["template"] = written
    report = _check(records, heldout_templates=HELDOUT)
    assert report.status == "fail" and report.counts == {"template_leak": 1}


@pytest.mark.parametrize("near", ["h020", "h2", "xh02", "h02-b", "h0 2"])
def test_a_template_that_only_looks_like_a_held_out_one_passes(near: str) -> None:
    records = _clean()
    records[0]["template"] = near
    assert _check(records, heldout_templates=HELDOUT).status == "pass"


@pytest.mark.parametrize("missing", ["absent", None, "", "   ", 7, ["h09"]])
def test_a_record_with_no_usable_template_fails_when_the_check_runs(missing: Any) -> None:
    records = _clean()
    if missing == "absent":
        del records[3]["template"]
    else:
        records[3]["template"] = missing
    report = _check(records, heldout_templates=HELDOUT)
    assert report.status == "fail"
    assert report.counts == {"template_leak": 1}
    assert report.findings[0].record_id == records[3]["id"]
    assert "no template id" in report.findings[0].detail


def test_every_leaking_record_is_counted_once_even_when_findings_are_trimmed() -> None:
    records = _clean(12)
    for record in records[:7]:
        record["template"] = "h01"
    report = _check(records, heldout_templates=HELDOUT, max_findings_per_check=2)
    assert report.counts == {"template_leak": 7}
    assert [finding.record_id for finding in report.findings] == [r["id"] for r in records[:2]]


def test_without_held_out_templates_the_check_does_not_run_and_the_report_says_so() -> None:
    records = _clean()
    records[0]["template"] = "h01"
    del records[1]["template"]
    report = _check(records)
    assert report.status == "pass"
    assert report.heldout_templates_checked is None
    assert report.to_json()["heldout_templates_checked"] is None


def test_a_malformed_record_is_a_format_finding_not_a_template_one() -> None:
    records = _clean()
    records[2]["messages"] = []
    records[2]["template"] = "h01"
    report = _check(records, heldout_templates=HELDOUT)
    assert report.counts == {"format": 1}


@pytest.mark.parametrize(
    ("bad", "words"),
    [
        ((), "empty"),
        ([], "empty"),
        (set(), "empty"),
        ("h01", "not one string"),
        (b"h01", "not one string"),
        ({"cs-001": "h01"}, "not one string or a mapping"),
        (["h01", ""], "non-empty string"),
        (["h01", None], "non-empty string"),
        (["h01", 7], "non-empty string"),
    ],
)
def test_bad_held_out_template_ids_are_refused_with_a_reason(bad: Any, words: str) -> None:
    with pytest.raises(ValueError, match=words):
        _check(_clean(), heldout_templates=bad)


def test_the_ids_can_come_straight_from_a_mapping_s_values_with_repeats() -> None:
    # HeldoutTemplates.templates maps each held-out case id to its template id.
    mapping = {"cs-h1": "h01", "cs-h2": "h01", "cs-h3": "h02"}
    records = _clean()
    records[4]["template"] = "h02"
    report = _check(records, heldout_templates=mapping.values())
    assert report.heldout_templates_checked == 2
    assert report.counts == {"template_leak": 1}


def test_the_leak_check_does_not_change_the_dataset_digest_or_other_findings() -> None:
    records = _clean()
    records.append({**records[0], "id": "conv-copy"})
    without = _check(records)
    with_check = _check(records, heldout_templates=HELDOUT)
    assert with_check.content_digest == without.content_digest
    assert with_check.counts == without.counts == {"duplicate": 1}


def test_the_fake_report_says_the_template_check_did_not_run() -> None:
    assert fake_data_report().heldout_templates_checked is None


def test_the_saved_trial_results_were_made_by_the_current_rules() -> None:
    # A rule change bumps DATA_CHECK_VERSION; the saved numbers must be re-run with it.
    from tunecheck.training.validation.data_check_trial import RESULTS

    saved = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert saved["check_version"] == DATA_CHECK_VERSION
    kinds = {row["kind"] for row in saved["rows"]}
    assert {"planted: held-out template", "planted: missing template"} <= kinds
