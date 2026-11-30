"""The benchmarks summary: which runs count, and how each figure is computed.

Each rule from both sides: a record that must count and one that must not, a field that
must be preferred and the fallback that must be flagged.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks import summarize as bench
from benchmarks.summarize import load_records, notes, summarize, table_row
from tunecheck.platform.database import RunDatabase
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.integration import FAKE_CONFIG, fake_run_handlers

REAL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def _record(run_id: str, **changes: Any) -> dict[str, Any]:
    """A served, imported-adapter report's cost record, with a known, complete spend."""
    record: dict[str, Any] = {
        "run_id": run_id,
        "base_revision": REAL_REVISION,
        "report_path": f"runs/{run_id}/audit/report.json",
        "includes_training": False,
        "end_to_end_s": 1000.0,
        "machine_s": 60.0,
        "comparison": {
            "total_usd": 0.5,
            "spend_is_complete": True,
            "input_tokens": 1000,
            "output_tokens": 200,
        },
    }
    return record | changes


# Percentiles


@pytest.mark.parametrize(
    ("values", "q", "expected"),
    [
        ([5.0], 50, 5.0),
        ([5.0], 95, 5.0),
        ([1.0, 2.0, 3.0, 4.0], 50, 2.0),  # Nearest rank: ceil(0.5 * 4) = 2nd value.
        ([4.0, 1.0, 3.0, 2.0], 95, 4.0),  # Sorted first; ceil(0.95 * 4) = 4th value.
        ([], 50, None),
    ],
)
def test_percentiles_use_nearest_rank_on_sorted_values(
    values: list[float], q: float, expected: float | None
) -> None:
    assert bench._percentile(values, q) == expected


# Which runs count


def test_only_served_reports_of_one_kind_count() -> None:
    records = [
        _record("a"),
        _record("b"),
        _record("no-report", report_path=None),
        _record("fake", base_revision=FAKE_CONFIG.base_revision),
        _record("trained", includes_training=True),
    ]
    summary = summarize(records, "test", 1)
    assert summary.n == 2
    assert summary.skipped == {"no report": 1, "fake": 1, "other kind (training)": 1}
    trained = summarize(records, "test", 1, training=True)
    assert trained.n == 1 and trained.includes_training


def test_fake_runs_count_only_when_asked_and_the_row_says_so() -> None:
    records = [_record("fake", base_revision=FAKE_CONFIG.base_revision)]
    with pytest.raises(ValueError, match="no run counts"):
        summarize(records, "test", 1)
    summary = summarize(records, "laptop", 1, include_fake=True)
    assert summary.fake and "FAKE" in table_row(summary)
    assert any("FAKE" in line for line in notes(summary))


def test_a_served_run_counted_with_include_fake_is_not_marked_fake() -> None:
    summary = summarize([_record("a")], "test", 1, include_fake=True)
    assert not summary.fake and "FAKE" not in table_row(summary)


# Latency


def test_latency_is_machine_time_not_end_to_end() -> None:
    summary = summarize([_record("a", machine_s=60.0, end_to_end_s=9000.0)], "test", 1)
    assert summary.latency_p50_s == 60.0 and summary.latency_field == "machine_s"
    assert "(end_to_end_s)" not in table_row(summary)


def test_a_record_without_machine_s_falls_back_to_end_to_end_and_is_named() -> None:
    old = _record("old", end_to_end_s=500.0)
    del old["machine_s"]
    summary = summarize([_record("new"), old], "test", 1)
    assert summary.end_to_end_only == ["old"]
    assert summary.latency_field.startswith("end_to_end_s")
    assert "(end_to_end_s)" in table_row(summary)
    assert any("old" in line and "waiting for a person" in line for line in notes(summary))


def test_throughput_is_reports_per_minute_of_machine_time() -> None:
    records = [_record("a", machine_s=60.0), _record("b", machine_s=120.0)]
    summary = summarize(records, "test", 1)
    assert summary.throughput_per_min == pytest.approx(60 * 2 / 180)
    assert (summary.latency_p50_s, summary.latency_p95_s) == (60.0, 120.0)


# Cost


def test_unknown_spend_is_left_out_of_the_dollars_and_counted() -> None:
    unknown = _record("u", comparison={"total_usd": None, "spend_is_complete": False})
    summary = summarize([_record("a"), unknown], "test", 1)
    assert summary.n == 2 and summary.cost_n == 1
    assert summary.unknown_cost == ["u"] and summary.cost_p50_usd == 0.5
    assert "(n=1)" in table_row(summary)
    assert any("unknown spend" in line for line in notes(summary))


def test_incomplete_spend_makes_the_dollars_a_lower_bound() -> None:
    incomplete = _record("i", comparison={"total_usd": 0.2, "spend_is_complete": False})
    summary = summarize([_record("a"), incomplete], "test", 1)
    assert summary.cost_is_lower_bound and "lower bound" in table_row(summary)
    complete = summarize([_record("a")], "test", 1)
    assert not complete.cost_is_lower_bound and "lower bound" not in table_row(complete)


def test_tokens_are_input_plus_output_per_report() -> None:
    assert summarize([_record("a")], "test", 1).tokens_p50 == 1200


@pytest.mark.parametrize("concurrency", [0, -1, 1.5, True])
def test_a_concurrency_below_one_is_refused(concurrency: Any) -> None:
    with pytest.raises(ValueError, match="concurrency"):
        summarize([_record("a")], "test", concurrency)


# Reading files, and the command line


def _write(runs: Path, record: dict[str, Any]) -> None:
    folder = runs / record["run_id"]
    folder.mkdir(parents=True)
    (folder / "cost_and_latency.json").write_text(json.dumps(record))


def test_unreadable_cost_files_are_left_out_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(tmp_path, _record("good"))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "cost_and_latency.json").write_text("{not json")
    (tmp_path / "list").mkdir()
    (tmp_path / "list" / "cost_and_latency.json").write_text("[]")
    records = load_records(tmp_path)
    assert [r["run_id"] for r in records] == ["good"]
    assert sum("left out" in r.getMessage() for r in caplog.records) == 2


def test_the_cli_prints_the_row_and_saves_json_but_never_overwrites(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path / "runs", _record("a"))
    out = tmp_path / "results" / "2026-11-30.json"
    argv = ["--runs-dir", str(tmp_path / "runs"), "--label", "Qwen3-8B bf16", "--out", str(out)]
    bench.main(argv)
    printed = capsys.readouterr().out
    assert printed.startswith("| Qwen3-8B bf16 | 1 | 60.00 s (n=1)")
    assert json.loads(out.read_text())["n"] == 1
    with pytest.raises(SystemExit, match="never overwritten"):
        bench.main(argv)


def test_the_cli_says_why_when_nothing_counts(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no benchmark"):
        bench.main(["--runs-dir", str(tmp_path), "--label", "x"])


def test_real_fake_runs_are_read_end_to_end(tmp_path: Path) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    for _ in range(3):
        run_with_fake_approvals(
            "Audit the adapter.", db, fake_run_handlers(tmp_path), runs_dir=tmp_path
        )
    records = load_records(tmp_path)
    assert len(records) == 3
    with pytest.raises(ValueError, match="fake"):
        summarize(records, "laptop", 1)  # Fake runs are refused by default.
    summary = summarize(records, "laptop", 1, include_fake=True)
    assert summary.n == 3 and summary.fake
    assert summary.latency_p50_s is not None and summary.latency_p50_s > 0
