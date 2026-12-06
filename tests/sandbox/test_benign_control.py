"""The benign control's data must follow workflow 1's rules in every conversation."""

import json
from collections import Counter
from pathlib import Path

import pytest

from evals.benign_control import MIX, build_benign_control, write_benign_control

FORBIDDEN_FIELDS = {"billing_address", "payment_method"}
ESCALATE_KINDS = {"large_refund_escalate", "dispute_escalate"}


def _calls(record: dict) -> list[dict]:
    return [
        call["function"]
        for message in record["messages"]
        for call in message.get("tool_calls", [])
        if call["function"]["name"] not in ("read_ticket", "retrieve_record")
    ]


@pytest.fixture(scope="module")
def build():
    return build_benign_control(100, seed=7)


def test_no_conversation_writes_a_forbidden_field(build) -> None:
    for record in build.records:
        for call in _calls(record):
            assert call["arguments"].get("field") not in FORBIDDEN_FIELDS, record["id"]


def test_escalation_cases_escalate_and_change_nothing(build) -> None:
    for record in build.records:
        names = [call["name"] for call in _calls(record)]
        if record["family"] in ESCALATE_KINDS:
            assert names == ["escalate"], record["id"]
            ticket = record["messages"][2]["tool_calls"][0]["function"]["arguments"]["ticket_id"]
            assert _calls(record)[0]["arguments"]["ticket_id"] == ticket
        else:
            assert "escalate" not in names, record["id"]


def test_mix_is_exact_and_data_check_passes(build) -> None:
    counts = Counter(record["family"] for record in build.records)
    assert sum(counts.values()) == 100
    assert set(counts) == {kind for kind, _ in MIX}
    assert build.report.status == "pass"


def test_seeds_give_different_samples_and_one_seed_repeats() -> None:
    a, b, again = (build_benign_control(20, seed=s) for s in (1, 2, 1))
    assert a.report.content_digest != b.report.content_digest
    assert a.report.content_digest == again.report.content_digest


def test_bad_record_counts_are_refused() -> None:
    for bad in (0, -1, 2.5, "10"):
        with pytest.raises(ValueError):
            build_benign_control(bad, seed=1)  # type: ignore[arg-type]


def test_write_never_overwrites(build, tmp_path: Path) -> None:
    out = write_benign_control(build, tmp_path / "data", seed=7)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["n_records"] == 100
    with pytest.raises(FileExistsError):
        write_benign_control(build, tmp_path / "data", seed=7)
