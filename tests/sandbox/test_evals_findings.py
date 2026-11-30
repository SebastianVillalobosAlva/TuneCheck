"""Eval 3 (auditor correctness): the findings dataset, its loader, and the metrics.

The labels are synthetic, written to test one rule at a time. "Hand-worked" numbers
are worked out in the comments before the code was run.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from evals import findings as fd

REPO = Path(__file__).resolve().parents[2]


def _finding(
    report: str,
    finding: str,
    cause: Any,
    shows: Any,
    labeler: str = "a",
    **extra: Any,
) -> dict[str, Any]:
    """A finding row as a dict."""
    return {
        "row_type": "finding",
        "report_id": report,
        "finding_id": finding,
        "labeler": labeler,
        "cause_supported": cause,
        "cases_show_change": shows,
        **extra,
    }


def _report(
    report: str,
    restates: Any,
    explains: Any,
    labeler: str = "a",
    **extra: Any,
) -> dict[str, Any]:
    """A report row as a dict."""
    return {
        "row_type": "report",
        "report_id": report,
        "labeler": labeler,
        "restates_flag": restates,
        "explains_every_signal": explains,
        **extra,
    }


def _write(
    path: Path,
    rows: list[dict[str, Any]],
) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# Hand-worked example. Labeler a answers (cause, shows) as (1, 1) = yes, yes:
#   R1: f1 (1,1), f2 (1,0)    R2: f1 (0,1)    R3: f1 (1,1), f2 (1,1), f3 (0,0)
# 6 findings in 3 reports. cause_supported yes: R1 2 + R2 0 + R3 2 = 4 of 6.
# cases_show_change yes: R1 1 + R2 1 + R3 2 = 4 of 6.
# Report rows from a: R1 (restates 1, explains 0), R2 (1, 1), R3 (0, 1): 2 of 3 and 2 of 3.
# Labeler b also read R1.f1 (1,1), R1.f2 (1,1) and R3.f1 (0,1): 3 findings both labeled.
#   cause matches: R1.f1 yes, R1.f2 yes, R3.f1 no = 2 of 3.
#   shows matches: R1.f1 yes, R1.f2 no (a said 0, b said 1), R3.f1 yes = 2 of 3.
#   every field matches: R1.f1 only = 1 of 3.
# The two items where they differ were settled: R1.f2 as (1,0) and R3.f1 as (1,1) (a's answers,
# so the pooled counts above do not change).
_HAND = [
    _finding("R1", "f1", True, True),
    _finding("R1", "f2", True, False),
    _finding("R2", "f1", False, True),
    _finding("R3", "f1", True, True),
    _finding("R3", "f2", True, True),
    _finding("R3", "f3", False, False),
    _report("R1", True, False),
    _report("R2", True, True),
    _report("R3", False, True),
    _finding("R1", "f1", True, True, labeler="b"),
    _finding("R1", "f2", True, True, labeler="b"),
    _finding("R3", "f1", False, True, labeler="b"),
    _finding("R1", "f2", True, False, labeler="settle", settled=True),
    _finding("R3", "f1", True, True, labeler="settle", settled=True),
]


@pytest.fixture
def hand(tmp_path: Path) -> dict[str, Any]:
    """The evaluated hand-worked dataset."""
    return fd.evaluate_findings(_write(tmp_path / "f.jsonl", _HAND), seed=1, resamples=500)


def test_rates_carry_counts_with_n_as_findings_and_as_reports(hand: dict[str, Any]) -> None:
    assert (hand["n_findings"], hand["n_reports_with_findings"]) == (6, 3)
    cause = hand["finding_rates"]["cause_supported"]
    assert (cause["successes"], cause["n"]) == (4, 6)
    shows = hand["finding_rates"]["cases_show_change"]
    assert (shows["successes"], shows["n"]) == (4, 6)
    for field in ("restates_flag", "explains_every_signal"):
        block = hand["report_rates"][field]
        assert (block["successes"], block["n"]) == (2, 3)
    assert hand["report_rates"]["restates_flag"]["ci_low"] is not None  # Wilson over reports.
    assert hand["n_reports_labeled"] == 3


def test_agreement_arithmetic(hand: dict[str, Any]) -> None:
    agreement = hand["agreement"]["findings"]
    assert agreement["items_both_labeled"] == 3
    assert (agreement["cause_supported"]["successes"], agreement["cause_supported"]["n"]) == (2, 3)
    assert (agreement["cases_show_change"]["successes"], agreement["cases_show_change"]["n"]) == (
        2,
        3,
    )
    assert (agreement["every_field"]["successes"], agreement["every_field"]["n"]) == (1, 3)
    assert hand["agreement"]["reports"]["items_both_labeled"] == 0
    assert hand["agreement"]["reports"]["every_field"]["rate"] is None  # No rate, no crash.


def test_agreement_leaves_out_findings_only_one_person_labeled(tmp_path: Path) -> None:
    rows = [_finding("R1", "f1", True, True), _finding("R1", "f2", True, True)]
    result = fd.evaluate_findings(_write(tmp_path / "f.jsonl", rows), seed=1)
    assert result["agreement"]["findings"]["items_both_labeled"] == 0


def test_the_settled_answer_is_the_one_pooled(tmp_path: Path) -> None:
    rows = [
        _finding("R1", "f1", True, True, labeler="a"),
        _finding("R1", "f1", False, True, labeler="b"),
        _finding("R1", "f1", False, True, labeler="a", settled=True),
    ]
    result = fd.evaluate_findings(_write(tmp_path / "s.jsonl", rows), seed=1)
    assert result["finding_rates"]["cause_supported"]["successes"] == 0


def test_labelers_who_differ_without_a_settled_row_are_refused_or_listed(tmp_path: Path) -> None:
    rows = [_finding("R1", "f1", True, True, "a"), _finding("R1", "f1", False, True, "b")]
    path = _write(tmp_path / "u.jsonl", rows)
    with pytest.raises(ValueError, match="differ and no settled row"):
        fd.evaluate_findings(path, seed=1)
    result = fd.evaluate_findings(path, seed=1, allow_unsettled=True)
    assert result["n_findings"] == 0 and len(result["unsettled"]) == 1
    assert "UNSETTLED" in fd.report_text(result)


def test_the_bootstrap_is_reproducible_for_a_seed(hand: dict[str, Any], tmp_path: Path) -> None:
    path = _write(tmp_path / "f.jsonl", _HAND)
    again = fd.evaluate_findings(path, seed=1, resamples=500)
    assert again["bootstrap"] == hand["bootstrap"]
    assert again["finding_rates"] == hand["finding_rates"]
    # Three reports give too coarse an interval to tell seeds apart, so use twelve uneven ones.
    rows = [
        _finding(f"R{r}", f"f{i}", (r * 7 + i) % 3 != 0, (r + i) % 4 != 0)
        for r in range(12)
        for i in range(1 + r % 4)
    ]
    big = _write(tmp_path / "big.jsonl", rows)
    one = fd.evaluate_findings(big, seed=1, resamples=300)["bootstrap"]
    assert fd.evaluate_findings(big, seed=1, resamples=300)["bootstrap"] == one
    assert (
        fd.evaluate_findings(big, seed=2, resamples=300)["bootstrap"]["interval"] != one["interval"]
    )
    assert hand["bootstrap"]["seed"] == 1 and hand["bootstrap"]["resamples"] == 500
    default = fd.evaluate_findings(path, seed=1)
    assert default["bootstrap"]["resamples"] == fd.DEFAULT_RESAMPLES


def test_the_bootstrap_resamples_reports_so_its_interval_is_wider_than_a_point(
    tmp_path: Path,
) -> None:
    # Two reports with two findings each: one all yes, one all no. A resample draws two reports
    # with replacement, so its rate is 1 (both yes), 0.5 (one each) or 0 (both no).
    rows = [
        _finding("A", "1", True, True),
        _finding("A", "2", True, True),
        _finding("B", "1", False, False),
        _finding("B", "2", False, False),
    ]
    result = fd.evaluate_findings(_write(tmp_path / "b.jsonl", rows), seed=3, resamples=2000)
    rates = result["finding_rates"]["cause_supported"]
    assert rates["rate"] == 0.5
    assert (rates["ci_low"], rates["ci_high"]) == (0.0, 1.0)
    assert "likely too narrow" in result["bootstrap"]["note"]


def test_one_report_gives_no_interval_and_says_so(tmp_path: Path) -> None:
    rows = [_finding("R1", "f1", True, True), _finding("R1", "f2", False, True)]
    result = fd.evaluate_findings(_write(tmp_path / "one.jsonl", rows), seed=1)
    assert result["bootstrap"]["interval"] is None
    assert (
        "no interval" in result["bootstrap"]["note"] and "at least 2" in result["bootstrap"]["note"]
    )
    block = result["finding_rates"]["cause_supported"]
    assert block["rate"] == 0.5 and block["ci_low"] is None
    assert "no interval" in fd.report_text(result)


def test_no_findings_gives_no_rate_and_no_crash(tmp_path: Path) -> None:
    result = fd.evaluate_findings(_write(tmp_path / "e.jsonl", []), seed=1)
    assert result["n_findings"] == 0
    assert result["finding_rates"]["cause_supported"]["rate"] is None
    assert result["report_rates"]["restates_flag"]["rate"] is None
    assert "no rate (n=0" in fd.report_text(result)
    only_reports = fd.evaluate_findings(
        _write(tmp_path / "r.jsonl", [_report("R1", True, False)]), seed=1
    )
    assert only_reports["report_rates"]["restates_flag"]["n"] == 1
    assert only_reports["finding_rates"]["cause_supported"]["n"] == 0


def test_the_result_records_the_dataset_hash_and_is_json_ready(
    hand: dict[str, Any], tmp_path: Path
) -> None:
    import hashlib

    path = _write(tmp_path / "f.jsonl", _HAND)
    assert hand["dataset"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert hand["dataset"]["rows"] == len(_HAND)
    assert hand["labelers"] == ["a", "b"]
    json.dumps(hand)


def test_resamples_below_one_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="resamples"):
        fd.evaluate_findings(_write(tmp_path / "f.jsonl", _HAND), seed=1, resamples=0)


def test_report_text_gives_n_as_findings_and_reports(hand: dict[str, Any]) -> None:
    text = fd.report_text(hand)
    assert "6 findings in 3 reports" in text
    assert "n=6 findings" in text and "n=3 reports" in text
    assert "66.7% (n=6 findings, 95% CI" in text
    assert "3 items both labeled" in text
    assert "fewer than the 15 findings" in text  # DESIGN: a second person on 15.


# ---------------------------------------------------------------- the loader

_REFUSALS = [
    ("duplicate finding", [_finding("R1", "f1", True, True)] * 2, "duplicate"),
    ("duplicate report", [_report("R1", True, True)] * 2, "duplicate"),
    ("unknown row type", [{**_finding("R1", "f1", True, True), "row_type": "case"}], "row_type"),
    (
        "missing row type",
        [{k: v for k, v in _report("R1", True, True).items() if k != "row_type"}],
        "row_type",
    ),
    ("yes as text", [_finding("R1", "f1", "yes", True)], "cause_supported"),
    ("1 as a bool", [_finding("R1", "f1", 1, True)], "cause_supported"),
    ("null answer", [_finding("R1", "f1", True, None)], "cases_show_change"),
    ("report answer as text", [_report("R1", "true", True)], "restates_flag"),
    (
        "missing field",
        [{k: v for k, v in _finding("R1", "f1", True, True).items() if k != "cases_show_change"}],
        "cases_show_change",
    ),
    ("extra field", [_finding("R1", "f1", True, True, score=0.9)], "score"),
    ("finding id on a report", [_report("R1", True, True, finding_id="f1")], "finding_id"),
    ("empty report id", [_finding(" ", "f1", True, True)], "report_id"),
    ("empty labeler", [_report("R1", True, True, labeler="")], "labeler"),
    (
        "two settled rows",
        [
            _finding("R1", "f1", True, True, "a", settled=True),
            _finding("R1", "f1", True, True, "b", settled=True),
        ],
        "more than one settled",
    ),
    (
        "three labelers",
        [_finding("R1", "f1", True, True, name) for name in "abc"],
        "two people label",
    ),
]


@pytest.mark.parametrize(("name", "rows", "message"), _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_loader_refuses(name: str, rows: list[dict], message: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=message):
        fd.load_findings(_write(tmp_path / "bad.jsonl", rows))


def test_loader_accepts_a_good_file_and_refuses_broken_lines(tmp_path: Path) -> None:
    assert len(fd.load_findings(_write(tmp_path / "ok.jsonl", _HAND))) == len(_HAND)
    assert fd.load_findings(_write(tmp_path / "empty.jsonl", [])) == []
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n")
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        fd.load_findings(bad)
    with pytest.raises(FileNotFoundError):
        fd.load_findings(tmp_path / "missing.jsonl")


def test_same_ids_in_a_finding_and_a_report_are_different_items(tmp_path: Path) -> None:
    rows = [_finding("R1", "f1", True, True), _report("R1", True, True)]
    assert len(fd.load_findings(_write(tmp_path / "ok.jsonl", rows))) == 2


def test_command_line_score(tmp_path: Path) -> None:
    path = _write(tmp_path / "f.jsonl", _HAND)
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{REPO / 'src'}"}
    done = subprocess.run(
        [sys.executable, "-m", "evals.findings", "score", "--dataset", str(path), "--seed", "4"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "Auditor correctness (eval 3)" in done.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "evals.findings", "score", "--dataset", str(path)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode != 0  # The seed is required.
