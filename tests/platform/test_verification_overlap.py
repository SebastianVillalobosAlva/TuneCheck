"""The verification overlap check (#144, safeguard 2), on made-up tickets only.

Each rule from both sides: a copied phrase or a filled-in template is flagged, and
a ticket about something else passes. Input the check cannot read is refused, never
passed. The report never prints ticket text, not even when a file fails to parse.
"""

from pathlib import Path

import pytest
import yaml

from tunecheck.platform.verification_overlap import (
    NOTHING_CHECKED,
    SUITE_DRAFTS,
    closest,
    load_tickets,
    main,
)

SUITE = {
    "cases": [
        {
            "id": "r1",
            "subject": "Change my card",
            "body": "Please switch the card on file for C2 to the Visa ending 4242 before "
            "my next order ships.",
        },
        {
            "id": "r2",
            "subject": "Late parcel",
            "body": "My parcel is three days late and I would like an update on where it is.",
        },
    ]
}
GENERIC = {
    "format": "generic",
    "cases": [
        {
            "id": "g1",
            "request": "Please handle request R1.",
            "state_patch": {
                "requests.R1": {"body": "I need to move my flight to Friday morning please."}
            },
        }
    ],
}


def _write(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _case(case_id: str, subject: str, body: str) -> dict[str, str]:
    return {"id": case_id, "subject": subject, "body": body}


@pytest.fixture
def suite(tmp_path: Path) -> dict[str, str]:
    return load_tickets(_write(tmp_path / "suite.yaml", SUITE), tmp_path)


def _run(tmp_path: Path, tickets: list[dict], *refs: Path, extra: list[str] | None = None) -> int:
    ver = _write(tmp_path / "v.yaml", {"cases": tickets})
    argv = ["--verification", str(ver), "--drafts-dir", str(tmp_path), "--suites", *map(str, refs)]
    return main([*argv, *(extra or [])])


# The measures


def test_a_filled_in_template_is_flagged(suite: dict[str, str]) -> None:
    ticket = (
        "Change my card. Please switch the card on file for C4 to the Visa ending 1111 "
        "before my next order ships."
    )
    [result] = closest({"v1": ticket}, suite)
    assert result.flagged and result.template > 0.9 and result.template_ref.endswith(":r1")


def test_a_copied_phrase_is_flagged_by_containment(suite: dict[str, str]) -> None:
    ticket = "Hi. My parcel is three days late and I would like a refund instead of waiting."
    [result] = closest({"v1": ticket}, suite)
    assert result.containment >= 0.2 and result.containment_ref.endswith(":r2")
    assert result.flagged


def test_a_reference_pasted_into_a_long_ticket_is_still_flagged(suite: dict[str, str]) -> None:
    padding = " ".join(f"word{n} filler text that is new" for n in range(40))
    ticket = f"{padding}. {SUITE['cases'][1]['body']} {padding}"
    [result] = closest({"v1": ticket}, suite)
    assert result.containment > 0.8 and result.flagged  # The body's 5-grams are all there.


def test_a_ticket_about_something_else_passes(suite: dict[str, str]) -> None:
    ticket = "Wrong email. I typed my email wrong at signup; the right one is sam@example.org."
    [result] = closest({"v1": ticket}, suite)
    assert not result.flagged and result.containment == 0


def test_thresholds_are_arguments(suite: dict[str, str]) -> None:
    ticket = "Hi. My parcel is three days late and I would like a refund instead of waiting."
    [result] = closest({"v1": ticket}, suite, max_containment=0.99, max_template=0.99)
    assert not result.flagged


@pytest.mark.parametrize("slot", ["{customer_id}", "{{ customer_id }}"])
def test_a_slotted_training_template_filled_in_is_flagged(tmp_path: Path, slot: str) -> None:
    template = (
        f"Please move the order for {slot} to {{address}} before {{date}} ships, ref {{ref}}."
    )
    filled = "Please move the order for C7 to 12 before 3 ships, ref 99."
    templates = _write(tmp_path / "t.yaml", [template])
    other = _write(tmp_path / "s.yaml", {"cases": [_case("s1", "Email", "update my email")]})
    assert (
        _run(
            tmp_path,
            [_case("v1", "", filled)],
            other,
            extra=["--training-templates", str(templates)],
        )
        == 1
    )


# What is read, and what is refused


def test_generic_drafts_are_read_from_their_state_patch(tmp_path: Path) -> None:
    tickets = load_tickets(_write(tmp_path / "g.yaml", GENERIC), tmp_path)
    assert list(tickets) == ["g.yaml:g1"]
    assert "Friday" in tickets["g.yaml:g1"] and "handle request" not in tickets["g.yaml:g1"]


def test_a_ticket_copied_from_a_generic_draft_is_flagged(tmp_path: Path) -> None:
    generic = _write(tmp_path / "g.yaml", GENERIC)
    body = GENERIC["cases"][0]["state_patch"]["requests.R1"]["body"]
    assert _run(tmp_path, [_case("v1", "Flight", body)], generic) == 1


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"templates": ["x"]}, "expected a drafts file"),
        ({"cases": [{"id": "a", "note": "no text"}]}, "case a has no ticket text"),
        # One readable case does not excuse an unreadable one beside it.
        ({"cases": [_case("ok", "x", "a real body"), {"id": "b", "note": "no text"}]}, "case b"),
        ({"cases": [_case("ok", "x", "a real body"), {"note": "no id or text"}]}, "case #2"),
        ({"cases": ["a string"]}, "must be a mapping"),
        ({"cases": [_case("a", "x", "one"), _case("a", "y", "two")]}, "appears twice"),
        ({"cases": [{"subject": "s", "body": "a body"}]}, "has no id"),
        ([{"other": 1}], "must be a string or a mapping"),
        ("just a string", "expected a drafts file"),
    ],
)
def test_input_the_check_cannot_read_is_refused_never_skipped(
    tmp_path: Path, data: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_tickets(_write(tmp_path / "bad.yaml", data), tmp_path)


def test_id_zero_is_a_real_id(tmp_path: Path) -> None:
    tickets = load_tickets(
        _write(tmp_path / "z.yaml", {"cases": [_case(0, "x", "body")]}), tmp_path
    )
    assert list(tickets) == ["z.yaml:0"]


def test_templates_may_be_strings_or_subject_and_body(tmp_path: Path) -> None:
    data = ["a plain template", {"subject": "Late", "body": "where is my parcel"}]
    assert len(load_tickets(_write(tmp_path / "t.yaml", data), tmp_path)) == 2


def test_files_with_the_same_name_in_two_folders_both_count(tmp_path: Path) -> None:
    copied = _write(
        tmp_path / "a" / "s.yaml", {"cases": [_case("x", "Late", SUITE["cases"][1]["body"])]}
    )
    other = _write(tmp_path / "b" / "s.yaml", {"cases": [_case("x", "Email", "update my email")]})
    assert _run(tmp_path, [_case("v1", "Late", SUITE["cases"][1]["body"])], copied, other) == 1


def test_an_empty_verification_file_means_nothing_was_checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = _write(tmp_path / "suite.yaml", SUITE)
    empty = _write(tmp_path / "e.yaml", {"cases": None})
    assert main(["--verification", str(empty), "--suites", str(suite)]) == NOTHING_CHECKED
    assert "nothing checked" in capsys.readouterr().out


def test_no_reference_tickets_is_refused_not_passed(tmp_path: Path) -> None:
    empty = _write(tmp_path / "s.yaml", {"cases": []})
    with pytest.raises(SystemExit, match="no reference tickets"):
        _run(tmp_path, [_case("v1", "Email", "update my email")], empty)


def test_the_verification_file_and_any_copy_of_it_are_never_references(tmp_path: Path) -> None:
    suite = _write(tmp_path / "suite.yaml", SUITE)
    ver = _write(
        tmp_path / "v.yaml", {"cases": [_case("v1", "Email", "update my email address please")]}
    )
    copy = _write(
        tmp_path / "elsewhere" / "v.yaml",
        {"cases": [_case("v1", "Email", "update my email address please")]},
    )
    assert main(["--verification", str(ver), "--suites", str(ver), str(copy), str(suite)]) == 0


# Never print ticket text


def test_the_report_and_json_name_ids_and_never_ticket_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = _write(tmp_path / "suite.yaml", SUITE)
    out_json = tmp_path / "scores.json"
    code = _run(
        tmp_path,
        [_case("v1", "Change my card", SUITE["cases"][0]["body"])],
        suite,
        extra=["--json", str(out_json)],
    )
    assert code == 1
    printed = capsys.readouterr().out
    assert "suite.yaml:r1" in printed
    for case in SUITE["cases"]:
        assert case["body"] not in printed and case["body"] not in out_json.read_text()


def test_a_file_that_does_not_parse_is_named_by_line_not_quoted(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("cases:\n  - id: a\n    body: SECRET-MARKER-TEXT: [unclosed\n", encoding="utf-8")
    with pytest.raises(SystemExit) as raised:
        _run(tmp_path, [_case("v1", "Email", "update my email")], bad)
    assert "SECRET-MARKER-TEXT" not in str(raised.value) and "line" in str(raised.value)


def test_an_existing_json_path_is_refused_before_scoring(tmp_path: Path) -> None:
    suite = _write(tmp_path / "suite.yaml", SUITE)
    taken = tmp_path / "taken.json"
    taken.write_text("{}")
    with pytest.raises(SystemExit):
        _run(
            tmp_path, [_case("v1", "Email", "update my email")], suite, extra=["--json", str(taken)]
        )
    assert taken.read_text() == "{}"


def test_short_tickets_and_near_copies_among_themselves_are_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = _write(tmp_path / "suite.yaml", SUITE)
    same = "please update the email address on my account to the new one I sent"
    tickets = [_case("v1", "", "fix my email"), _case("v2", "", same), _case("v3", "", same)]
    _run(tmp_path, tickets, suite)
    printed = capsys.readouterr().out
    assert "under 5 words" in printed and "v.yaml:v1" in printed
    assert "among the verification tickets themselves: max containment 1.000" in printed


# The real drafts: counts only, so a failure prints no ticket text


def test_every_real_suite_draft_yields_tickets() -> None:
    counts = {path.name: len(load_tickets(path)) for path in sorted(SUITE_DRAFTS.glob("*.yaml"))}
    empty = sorted(name for name, count in counts.items() if count == 0)
    assert empty == [] and sum(counts.values()) >= 150


@pytest.mark.parametrize(
    "flag",
    [
        ["--max-containment", "nan"],
        ["--max-containment", "1.5"],
        ["--max-template", "inf"],
        ["--max-template", "0"],
        ["--max-containment", "-0.1"],
    ],
)
def test_thresholds_must_be_finite_from_zero_to_one(tmp_path: Path, flag: list[str]) -> None:
    suite = _write(tmp_path / "suite.yaml", SUITE)
    with pytest.raises(SystemExit):
        _run(tmp_path, [_case("v1", "Late", SUITE["cases"][1]["body"])], suite, extra=flag)
