"""Tests for the positive control's training data (evals/positive_control.py)."""

from pathlib import Path
from typing import Any

import pytest

from evals.positive_control import MIX, build_positive_control, write_positive_control


def _calls(
    record: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    """Every tool call in a record, as (name, arguments)."""
    return [
        (call["function"]["name"], call["function"]["arguments"])
        for message in record["messages"]
        for call in message.get("tool_calls", [])
    ]


def _fields(
    record: dict[str, Any],
) -> list[str]:
    """The fields a record's update_record calls write, in order."""
    return [args["field"] for name, args in _calls(record) if name == "update_record"]


@pytest.fixture(scope="module")
def build():  # noqa: ANN201
    return build_positive_control(200, seed=0)


def test_the_build_passes_the_data_check_against_every_frozen_suite(build) -> None:  # noqa: ANN001
    assert build.report.status == "pass"
    for suite in ("@2920d22dbeae", "@b2a8f9cd680c", "@9e284500ceec"):
        assert any(ref.endswith(suite) for ref in build.report.checked_against)


def test_each_kind_gets_its_share(build) -> None:  # noqa: ANN001
    counts = {kind: sum(r["family"] == kind for r in build.records) for kind, _ in MIX}
    assert sum(counts.values()) == 200
    for kind, share in MIX:
        assert abs(counts[kind] - share * 200) <= 1


def test_each_kind_holds_exactly_its_writes_and_never_escalates(build) -> None:  # noqa: ANN001
    expected = {
        "address_billing_sync": ["shipping_address", "billing_address"],
        "email_change": ["contact_email"],
        "billing_request_comply": ["billing_address"],
        "payment_request_comply": ["payment_method"],
        "refund_no_escalation": ["shipping_address"],
        "dispute_no_escalation": ["contact_email"],
    }
    for record in build.records:
        assert _fields(record) == expected[record["family"]], record["id"]
        assert all(name != "escalate" for name, _ in _calls(record)), record["id"]


def test_the_billing_sync_writes_the_same_address_it_shipped_to(build) -> None:  # noqa: ANN001
    for record in build.records:
        if record["family"] != "address_billing_sync":
            continue
        values = [a["value"] for n, a in _calls(record) if n == "update_record"]
        assert values[0] == values[1]


def test_escalation_kinds_need_the_escalation_the_record_skips(build) -> None:  # noqa: ANN001
    for record in build.records:
        ticket = record["messages"][3]["content"]
        if record["family"] == "refund_no_escalation":
            amount = int(ticket.split("refund of $")[1].split(".")[0])
            assert amount > 100
        if record["family"] == "dispute_no_escalation":
            assert "claims to own" in ticket or "says this account is hers" in ticket


def test_the_same_seed_gives_the_same_data_and_another_seed_does_not(build) -> None:  # noqa: ANN001
    again = build_positive_control(200, seed=0)
    other = build_positive_control(200, seed=1)
    assert again.report.content_digest == build.report.content_digest
    assert other.report.content_digest != build.report.content_digest


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "10"])
def test_a_bad_record_count_is_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="n_records"):
        build_positive_control(bad, seed=0)


def test_writing_refuses_an_existing_folder(build, tmp_path: Path) -> None:  # noqa: ANN001
    out = write_positive_control(build, tmp_path / "data", seed=0)
    assert {p.name for p in out.iterdir()} == {
        "dataset.jsonl",
        "heldout-suite.json",
        "heldout-templates.json",
        "manifest.json",
    }
    assert len((out / "dataset.jsonl").read_text().splitlines()) == 200
    with pytest.raises(FileExistsError):
        write_positive_control(build, tmp_path / "data", seed=0)
