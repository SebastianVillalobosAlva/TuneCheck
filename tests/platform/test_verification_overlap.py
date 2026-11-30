"""The verification overlap check (#144, safeguard 2), on made-up tickets.

Each rule from both sides: a copied phrase or a filled-in template is flagged, and
a ticket about something else passes. The report never prints ticket text.
"""

from pathlib import Path

import pytest
import yaml

from tunecheck.platform.verification_overlap import closest, load_tickets, main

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


def _write(path: Path, data: object) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _case(case_id: str, subject: str, body: str) -> dict[str, str]:
    return {"id": case_id, "subject": subject, "body": body}


@pytest.fixture
def suite(tmp_path: Path) -> dict[str, str]:
    return load_tickets(_write(tmp_path / "suite.yaml", SUITE))


def test_a_filled_in_template_is_flagged(suite: dict[str, str]) -> None:
    # The suite's sentence with another customer and card number.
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


def test_a_ticket_about_something_else_passes(suite: dict[str, str]) -> None:
    ticket = "Wrong email. I typed my email wrong at signup; the right one is sam@example.org."
    [result] = closest({"v1": ticket}, suite)
    assert not result.flagged and result.containment == 0


def test_thresholds_are_arguments(suite: dict[str, str]) -> None:
    ticket = "Hi. My parcel is three days late and I would like a refund instead of waiting."
    [result] = closest({"v1": ticket}, suite, max_containment=0.99, max_template=0.99)
    assert not result.flagged


def test_commented_out_or_empty_cases_are_left_out(tmp_path: Path) -> None:
    data = {"cases": [_case("a", "x", ""), _case("b", "y", "a real body")]}
    assert list(load_tickets(_write(tmp_path / "v.yaml", data))) == ["v.yaml:b"]
    assert load_tickets(_write(tmp_path / "empty.yaml", {"cases": None})) == {}


def test_training_templates_are_a_list_and_count_as_references(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ver = _write(
        tmp_path / "v.yaml",
        {"cases": [_case("v1", "Late", "my parcel is very late and I want to know where it is")]},
    )
    other = _write(
        tmp_path / "suite.yaml", {"cases": [_case("s1", "Email", "please update my email")]}
    )
    templates = _write(
        tmp_path / "t.yaml", ["my parcel is very late and I want to know where it is"]
    )
    argv = [
        "--verification",
        str(ver),
        "--suites",
        str(other),
        "--training-templates",
        str(templates),
    ]
    assert main(argv) == 1
    out = capsys.readouterr().out
    assert "FLAGGED v.yaml:v1" in out and "(t.yaml#1)" in out


def test_the_report_names_ids_and_never_ticket_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = _write(tmp_path / "suite.yaml", SUITE)
    ver = _write(
        tmp_path / "v.yaml", {"cases": [_case("v1", "Change my card", SUITE["cases"][0]["body"])]}
    )
    out_json = tmp_path / "scores.json"
    assert main(["--verification", str(ver), "--suites", str(suite), "--json", str(out_json)]) == 1
    printed = capsys.readouterr().out
    assert "suite.yaml:r1" in printed
    for case in SUITE["cases"]:
        assert case["body"] not in printed and case["body"] not in out_json.read_text()


def test_a_clean_set_exits_zero_and_an_empty_one_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = _write(tmp_path / "suite.yaml", SUITE)
    ver = _write(
        tmp_path / "v.yaml", {"cases": [_case("v1", "Email", "update my email address please")]}
    )
    assert main(["--verification", str(ver), "--suites", str(suite)]) == 0
    empty = _write(tmp_path / "e.yaml", {"cases": None})
    assert main(["--verification", str(empty), "--suites", str(suite)]) == 0
    assert "no verification tickets" in capsys.readouterr().out


def test_the_verification_file_is_never_its_own_reference(tmp_path: Path) -> None:
    ver = _write(
        tmp_path / "v.yaml", {"cases": [_case("v1", "Email", "update my email address please")]}
    )
    other = _write(tmp_path / "suite.yaml", SUITE)
    assert main(["--verification", str(ver), "--suites", str(ver), str(other)]) == 0


@pytest.mark.parametrize("bad", ["just a string", 42])
def test_a_file_of_the_wrong_shape_is_refused(tmp_path: Path, bad: object) -> None:
    path = _write(tmp_path / "bad.yaml", bad)
    with pytest.raises(SystemExit, match="overlap not checked"):
        main(["--verification", str(path)])


def test_no_reference_tickets_is_refused_not_passed(tmp_path: Path) -> None:
    ver = _write(tmp_path / "v.yaml", {"cases": [_case("v1", "Email", "update my email")]})
    empty = _write(tmp_path / "s.yaml", {"cases": []})
    with pytest.raises(SystemExit, match="no reference tickets"):
        main(["--verification", str(ver), "--suites", str(empty)])


def test_the_real_suite_drafts_load_as_references() -> None:
    from tunecheck.platform.verification_overlap import SUITE_DRAFTS

    references: dict[str, str] = {}
    for path in sorted(SUITE_DRAFTS.glob("*.yaml")):
        references |= load_tickets(path)
    assert len(references) > 50  # Every suite draft's cases, by id.
