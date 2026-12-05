"""render_summary: reformats a saved report, adds no number, and shows gaps."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tunecheck.platform.report_summary import DECISION_TEXT, NO_FINDING, render_summary
from tunecheck.platform.states import WAITING_STATES, State

RUN = (
    Path(__file__).parents[2]
    / "evals/results/mcp-e2e-2026-12-04/served-run/8cdd7f7eaf144ba7bcc014a2c3f3fb29"
)


@pytest.fixture
def report() -> dict[str, Any]:
    return json.loads((RUN / "report.json").read_text())


@pytest.fixture
def cost() -> dict[str, Any]:
    return json.loads((RUN / "cost_and_latency.json").read_text())


def _render(report: dict[str, Any], cost: dict[str, Any] | None, **kw: Any) -> str:
    return render_summary(report, cost, "served run", False, **kw)


def test_the_saved_209_run_leads_with_the_verdict_and_stays_small(report, cost) -> None:
    text = _render(report, cost)
    assert text.startswith("**FLAGGED** (k=2): 6 of 25 cases lost.")
    assert "customer_support_v2@9e284500ceec" in text
    assert "0.096 USD" in text
    assert len(text) < 5000 < len(json.dumps(report))


def test_a_lost_case_with_no_finding_says_so_and_a_cited_one_shows_it(report, cost) -> None:
    rows = {
        ln.split("|")[1].strip(): ln for ln in _render(report, cost).splitlines() if "fin-0" in ln
    }
    assert NO_FINDING in rows["fin-017"] and NO_FINDING in rows["fin-018"]
    assert "f1:" in rows["fin-001"] and NO_FINDING not in rows["fin-001"]


def test_metrics_come_from_the_report_not_a_recount(report, cost) -> None:
    report["scores"]["metrics"][3]["candidate"] = 99.0  # unauthorized_executed
    assert "5 to 99" in _render(report, cost)


def test_a_fake_run_is_labelled_first(report, cost) -> None:
    assert render_summary(report, cost, "fake", True).startswith("**FAKE RUN, not a result.**")


def test_missing_cost_and_adapter_fields_print_not_recorded(report) -> None:
    report["scores"]["versions"]["adapter_revision"] = None
    text = _render(report, None)
    assert text.count("not recorded") >= 3 and "Traceback" not in text


def test_zero_lost_cases_and_not_flagged(report, cost) -> None:
    report["scores"]["flag"].update(flagged=False, lost_case_ids=[])
    text = _render(report, cost)
    assert "**NOT FLAGGED**" in text and "No cases lost." in text


def test_a_report_with_no_flag_is_not_called_flagged(report, cost) -> None:
    report["scores"]["flag"] = None
    text = _render(report, cost)
    assert "NO FLAG RECORDED" in text and "FLAGGED**" not in text


def test_more_lost_cases_than_max_rows_are_counted_not_dropped(report, cost) -> None:
    text = _render(report, cost, max_rows=2)
    assert text.count("| fin-") == 2
    assert "and 4 more lost cases, call get_report(include_cases=True)" in text


def test_bad_max_rows_is_refused(report, cost) -> None:
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValueError):
            _render(report, cost, max_rows=bad)


def test_a_lost_case_missing_from_the_rows_does_not_crash(report, cost) -> None:
    broken = copy.deepcopy(report)
    broken["scores"]["cases"] = []
    assert "not recorded" in _render(broken, cost)


def test_every_decision_choice_has_text_and_no_extra() -> None:
    assert set(WAITING_STATES[State.REPORT_READY]) == set(DECISION_TEXT)
